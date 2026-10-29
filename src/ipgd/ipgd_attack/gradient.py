from dataclasses import dataclass
import torch
from ipgd.constraints import clip_to_cost, cost_reference
import torch.nn.functional as F
from ipgd.preprocessing import OneHotGroup, build_feature_layout


@dataclass(frozen=True)
class AttackChoice:
    kind: str
    score: float
    feature_index: int | None = None
    direction: float | None = None
    group: OneHotGroup | None = None
    category_offset: int | None = None


def predict_probabilities(model, input_tensor):
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor).view(-1)
        return torch.sigmoid(logits)


def binary_from_probabilities(probabilities, threshold):
    return (probabilities >= threshold).to(torch.int64)


def bce_loss_by_row(model, input_tensor, target_binary):
    logits = model(input_tensor).view(-1)
    target = target_binary.float().view(-1)
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none")


def best_categorical_choice(row_values, row_gradient, onehot_groups):
    best_choice = None

    for group in onehot_groups:
        if group.stop - group.start < 2:
            continue

        group_values = row_values[group.start : group.stop]
        group_gradient = row_gradient[group.start : group.stop]
        active_offset = int(torch.argmax(group_values).item())
        active_gradient = group_gradient[active_offset]

        switch_scores = group_gradient - active_gradient
        switch_scores[active_offset] = -torch.inf
        score, category_offset = torch.max(switch_scores, dim=0)
        score_value = float(score.item())

        if best_choice is None or score_value > best_choice.score:
            best_choice = AttackChoice(
                kind="categorical",
                score=score_value,
                group=group,
                category_offset=int(category_offset.item()),
            )

    return best_choice


def best_numeric_choice(row_gradient, numerical_indices):
    if not numerical_indices:
        return None

    numeric_gradient = row_gradient[numerical_indices]
    score, offset = torch.max(torch.abs(numeric_gradient), dim=0)
    score_value = float(score.item())
    feature_index = numerical_indices[int(offset.item())]
    direction = float(torch.sign(row_gradient[feature_index]).item())

    if direction == 0.0:
        return None

    return AttackChoice(
        kind="numeric",
        score=score_value,
        feature_index=feature_index,
        direction=direction,
    )


def choose_attack_update(row_values, row_gradient, numerical_indices, onehot_groups):
    categorical_choice = best_categorical_choice(
        row_values=row_values,
        row_gradient=row_gradient,
        onehot_groups=onehot_groups,
    )
    numeric_choice = best_numeric_choice(
        row_gradient=row_gradient,
        numerical_indices=numerical_indices,
    )

    candidates = [
        choice
        for choice in [categorical_choice, numeric_choice]
        if choice is not None and choice.score > 0.0
    ]
    if not candidates:
        return None

    return max(candidates, key=lambda choice: choice.score)


def apply_attack_choice(attacked_tensor, row_index, choice, numeric_step, numeric_clip):
    if choice.kind == "numeric":
        next_value = attacked_tensor[row_index, choice.feature_index]
        next_value = next_value + numeric_step * choice.direction
        attacked_tensor[row_index, choice.feature_index] = torch.clamp(
            next_value,
            min=-numeric_clip,
            max=numeric_clip,
        )
        return

    if choice.kind == "categorical":
        group = choice.group
        attacked_tensor[row_index, group.start : group.stop] = 0.0
        attacked_tensor[row_index, group.start + choice.category_offset] = 1.0
        return

    raise ValueError(f"Unknown attack choice kind: {choice.kind}")


def constrained_gradient_attack(
    model,
    original_tensor,
    initial_binary,
    threshold,
    numerical_indices,
    onehot_groups,
    steps,
    numeric_step,
    numeric_clip,
    epsilon=3.0,
    reference_tensor=None,
):
    target_binary = initial_binary.detach().float().view(-1)
    original_tensor = original_tensor.detach()
    reference = cost_reference(original_tensor, reference_tensor, numerical_indices,
                               numeric_clip, epsilon)
    attacked_tensor = original_tensor.clone()
    attacked_tensor[:, numerical_indices] = attacked_tensor[:, numerical_indices].clamp(
        -numeric_clip, numeric_clip)
    for row_index in range(len(attacked_tensor)):
        attacked_tensor[row_index] = clip_to_cost(
            attacked_tensor[row_index], reference[row_index], epsilon, numerical_indices)
    row_count = attacked_tensor.shape[0]

    successful = torch.zeros(row_count, dtype=torch.bool, device=attacked_tensor.device)
    flip_step = torch.full(
        (row_count,),
        fill_value=-1,
        dtype=torch.int64,
        device=attacked_tensor.device,
    )
    update_count = torch.zeros(row_count, dtype=torch.int64, device=attacked_tensor.device)
    categorical_updates = torch.zeros(
        row_count, dtype=torch.int64, device=attacked_tensor.device
    )
    numeric_updates = torch.zeros(
        row_count, dtype=torch.int64, device=attacked_tensor.device
    )

    initial_loss = bce_loss_by_row(
        model=model,
        input_tensor=original_tensor,
        target_binary=target_binary,
    ).detach()

    final_step = 0
    stalled = False

    for step in range(1, steps + 1):
        active_rows = torch.where(~successful)[0]
        if active_rows.numel() == 0:
            break

        attack_input = attacked_tensor.detach().clone().requires_grad_(True)
        loss_by_row = bce_loss_by_row(
            model=model,
            input_tensor=attack_input,
            target_binary=target_binary,
        )
        loss = loss_by_row[active_rows].sum()

        model.zero_grad(set_to_none=True)
        loss.backward()

        gradient = attack_input.grad.detach()
        changed_rows = 0

        with torch.no_grad():
            for row_tensor in active_rows:
                row_index = int(row_tensor.item())
                choice = choose_attack_update(
                    row_values=attacked_tensor[row_index],
                    row_gradient=gradient[row_index],
                    numerical_indices=numerical_indices,
                    onehot_groups=onehot_groups,
                )
                if choice is None:
                    continue

                previous = attacked_tensor[row_index].clone()
                apply_attack_choice(
                    attacked_tensor=attacked_tensor,
                    row_index=row_index,
                    choice=choice,
                    numeric_step=numeric_step,
                    numeric_clip=numeric_clip,
                )
                attacked_tensor[row_index] = clip_to_cost(
                    attacked_tensor[row_index], reference[row_index], epsilon, numerical_indices
                )
                if torch.equal(previous, attacked_tensor[row_index]):
                    continue
                update_count[row_index] += 1
                if choice.kind == "categorical":
                    categorical_updates[row_index] += 1
                else:
                    numeric_updates[row_index] += 1
                changed_rows += 1

            attacked_probabilities = predict_probabilities(
                model=model,
                input_tensor=attacked_tensor,
            )
            attacked_binary = binary_from_probabilities(attacked_probabilities, threshold)
            newly_successful = (~successful) & (attacked_binary != initial_binary)
            flip_step[newly_successful] = step
            successful = successful | newly_successful

        final_step = step

        if changed_rows == 0:
            stalled = True
            break

    attacked_tensor = attacked_tensor.detach()
    attacked_loss = bce_loss_by_row(
        model=model,
        input_tensor=attacked_tensor,
        target_binary=target_binary,
    ).detach()

    return {
        "attacked_tensor": attacked_tensor,
        "initial_loss": initial_loss,
        "attacked_loss": attacked_loss,
        "final_step": final_step,
        "flipped_count": int(successful.sum().cpu()),
        "flip_step": flip_step.detach(),
        "update_count": update_count.detach(),
        "categorical_updates": categorical_updates.detach(),
        "numeric_updates": numeric_updates.detach(),
        "stalled": stalled,
    }
