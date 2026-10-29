import json
from dataclasses import dataclass
import torch
from ipgd.constraints import clip_to_cost, cost_reference
from ipgd.ipgd_attack.gradient import AttackChoice, bce_loss_by_row, binary_from_probabilities, predict_probabilities


@dataclass(frozen=True)
class AttackMethod:
    name: str
    categorical_switch_score: bool
    numeric_absolute_score: bool

ATTACK_METHODS = {
    'proposed': AttackMethod('proposed', True, True),
    'cat-only': AttackMethod('cat-only', True, False),
    'num-only': AttackMethod('num-only', False, True),
    'fully-naive': AttackMethod('fully-naive', False, False),
}

def _best_categorical_choice(row_values, row_gradient, onehot_groups, method):
    best = None
    for group in onehot_groups:
        if group.stop - group.start < 2:
            continue

        values = row_values[group.start : group.stop]
        gradients = row_gradient[group.start : group.stop]
        active_offset = int(torch.argmax(values).item())
        if method.categorical_switch_score:
            scores = gradients - gradients[active_offset]
            scores[active_offset] = -torch.inf
        else:
            # The naive rule also evaluates the current category.  When it has
            # the largest raw gradient, the group chooses to stay and therefore
            # cannot provide an update candidate for this step.
            scores = gradients
        score, destination = torch.max(scores, dim=0)
        if (
            not method.categorical_switch_score
            and int(destination.item()) == active_offset
        ):
            continue
        score_value = float(score.item())

        choice = AttackChoice(
            kind="categorical",
            score=score_value,
            group=group,
            category_offset=int(destination.item()),
        )
        if best is None or choice.score > best.score:
            best = choice
    return best


def _best_numeric_choice(
    row_values,
    row_gradient,
    numerical_indices,
    numeric_clip,
    method,
    numeric_step=None,
):
    best = None
    for feature_index in numerical_indices:
        gradient = float(row_gradient[feature_index].item())
        if method.numeric_absolute_score:
            score = abs(gradient)
            direction = 1.0 if gradient > 0 else -1.0 if gradient < 0 else 0.0
        else:
            score = gradient
            direction = 1.0

        if score <= 0.0 or direction == 0.0:
            continue

        value = float(row_values[feature_index].item())
        if direction > 0 and value >= numeric_clip:
            continue
        if direction < 0 and value <= -numeric_clip:
            continue
        if numeric_step is not None:
            next_value = max(
                -numeric_clip,
                min(numeric_clip, value + numeric_step * direction),
            )
            if next_value == value:
                continue

        choice = AttackChoice(
            kind="numeric",
            score=score,
            feature_index=feature_index,
            direction=direction,
        )
        if best is None or choice.score > best.score:
            best = choice
    return best


def choose_method_update(
    row_values,
    row_gradient,
    numerical_indices,
    onehot_groups,
    numeric_clip,
    method,
    numeric_step=None,
):
    """Select one feasible positive-score update, preferring categorical ties."""
    categorical = _best_categorical_choice(
        row_values, row_gradient, onehot_groups, method
    )
    numeric = _best_numeric_choice(
        row_values,
        row_gradient,
        numerical_indices,
        numeric_clip,
        method,
        numeric_step,
    )
    candidates = [
        choice
        for choice in (categorical, numeric)
        if choice is not None and choice.score > 0.0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda choice: choice.score)


def measure_method_gradient_maxima(
    row_values,
    row_gradient,
    numerical_indices,
    onehot_groups,
    method,
):
    """Return the maximum categorical and numeric score evaluated by a method.

    Enhanced categorical methods report max(g_j - g_active) over non-active
    categories, while naive categorical methods report max(g_j), including the
    active category. Enhanced numeric methods report max(abs(g_k)); naive
    numeric methods report max(g_k). These diagnostics intentionally ignore
    clipping and positivity so stalled rows remain observable.
    """
    if isinstance(method, str):
        method = ATTACK_METHODS[method]

    categorical_scores = []
    for group in onehot_groups:
        if group.stop - group.start < 2:
            continue
        values = row_values[group.start : group.stop]
        gradients = row_gradient[group.start : group.stop]
        if method.categorical_switch_score:
            active_offset = int(torch.argmax(values).item())
            scores = gradients - gradients[active_offset]
            scores[active_offset] = -torch.inf
            categorical_scores.append(float(torch.max(scores).item()))
        else:
            categorical_scores.append(float(torch.max(gradients).item()))

    categorical_max = (
        max(categorical_scores) if categorical_scores else None
    )
    if numerical_indices:
        numeric_gradients = row_gradient[numerical_indices]
        if method.numeric_absolute_score:
            numeric_max = float(torch.max(torch.abs(numeric_gradients)).item())
        else:
            numeric_max = float(torch.max(numeric_gradients).item())
    else:
        numeric_max = None
    return categorical_max, numeric_max


def inspect_onehot_gradient_groups(
    row_values,
    row_gradient,
    onehot_groups,
    tolerance=0.0,
):
    """Inspect how one-hot adjustment changes available positive choices.

    A group is a reversal when every raw gradient is strictly negative and at
    least one non-active category has a positive adjusted switch score
    ``g_j - g_active``.  Counts only include non-active categories because the
    active category is not an update choice.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be greater than or equal to 0.")

    observations = []
    for group in onehot_groups:
        group_size = group.stop - group.start
        if group_size < 2:
            continue

        values = row_values[group.start : group.stop]
        gradients = row_gradient[group.start : group.stop]
        active_offset = int(torch.argmax(values).item())
        active_gradient = gradients[active_offset]
        adjusted = gradients - active_gradient
        nonactive_mask = torch.ones(
            group_size, dtype=torch.bool, device=gradients.device
        )
        nonactive_mask[active_offset] = False

        active_raw_negative = bool(active_gradient < -tolerance)
        all_raw_negative = bool(torch.all(gradients < -tolerance))
        naive_positive_count = int(
            torch.sum(gradients[nonactive_mask] > tolerance).item()
        )
        adjusted_positive_mask = nonactive_mask & (adjusted > tolerance)
        enhanced_positive_count = int(torch.sum(adjusted_positive_mask).item())
        newly_positive_mask = (
            nonactive_mask
            & (gradients <= tolerance)
            & (adjusted > tolerance)
        )
        newly_positive_count = int(torch.sum(newly_positive_mask).item())
        negative_to_positive_mask = (
            nonactive_mask
            & (gradients < -tolerance)
            & (adjusted > tolerance)
        )
        negative_to_positive_count = int(
            torch.sum(negative_to_positive_mask).item()
        )
        active_negative_adjustment_opportunity = (
            active_raw_negative and newly_positive_count > 0
        )
        gradient_reversal = all_raw_negative and enhanced_positive_count > 0

        nonactive_offsets = torch.where(nonactive_mask)[0]
        best_relative_index = int(
            torch.argmax(adjusted[nonactive_mask]).item()
        )
        best_offset = int(nonactive_offsets[best_relative_index].item())
        categories = [str(category) for category in group.categories]
        raw_gradient_values = [
            float(value) for value in gradients.detach().cpu().tolist()
        ]
        adjusted_values = [
            float(value) for value in adjusted.detach().cpu().tolist()
        ]
        positive_categories = [
            categories[offset]
            for offset in torch.where(adjusted_positive_mask)[0].cpu().tolist()
        ]

        observations.append(
            {
                "group": group.name,
                "group_size": group_size,
                "active_offset": active_offset,
                "active_category": categories[active_offset],
                "active_gradient": float(active_gradient.item()),
                "raw_gradient_min": float(torch.min(gradients).item()),
                "raw_gradient_max": float(torch.max(gradients).item()),
                "active_raw_negative": active_raw_negative,
                "all_raw_negative": all_raw_negative,
                "naive_positive_choice_count": naive_positive_count,
                "enhanced_positive_choice_count": enhanced_positive_count,
                "potential_choice_gain_by_enhanced": newly_positive_count,
                "newly_positive_choice_count": newly_positive_count,
                "negative_to_positive_choice_count": (
                    negative_to_positive_count
                ),
                "active_negative_adjustment_opportunity": (
                    active_negative_adjustment_opportunity
                ),
                "gradient_reversal": gradient_reversal,
                "reversal_positive_choice_count": (
                    enhanced_positive_count if gradient_reversal else 0
                ),
                "best_nonactive_category": categories[best_offset],
                "best_nonactive_raw_gradient": raw_gradient_values[best_offset],
                "best_adjusted_gradient": adjusted_values[best_offset],
                "categories_json": json.dumps(categories, ensure_ascii=False),
                "raw_gradients_json": json.dumps(raw_gradient_values),
                "adjusted_gradients_json": json.dumps(adjusted_values),
                "positive_adjusted_categories_json": json.dumps(
                    positive_categories, ensure_ascii=False
                ),
                "newly_positive_categories_json": json.dumps(
                    [
                        categories[offset]
                        for offset in torch.where(newly_positive_mask)[0]
                        .cpu()
                        .tolist()
                    ],
                    ensure_ascii=False,
                ),
                "negative_to_positive_categories_json": json.dumps(
                    [
                        categories[offset]
                        for offset in torch.where(negative_to_positive_mask)[0]
                        .cpu()
                        .tolist()
                    ],
                    ensure_ascii=False,
                ),
            }
        )
    return observations


def _apply_choice(row_values, choice, numeric_step, numeric_clip):
    if choice.kind == "numeric":
        old_value = row_values[choice.feature_index].clone()
        row_values[choice.feature_index] = torch.clamp(
            old_value + numeric_step * choice.direction,
            min=-numeric_clip,
            max=numeric_clip,
        )
        return bool(row_values[choice.feature_index] != old_value)

    group = choice.group
    old_group = row_values[group.start : group.stop].clone()
    row_values[group.start : group.stop] = 0.0
    row_values[group.start + choice.category_offset] = 1.0
    return not torch.equal(old_group, row_values[group.start : group.stop])


def validate_constraints(attacked_tensor, numerical_indices, onehot_groups, numeric_clip):
    """Raise an informative error if a constrained update produced invalid data."""
    if numerical_indices:
        numeric = attacked_tensor[:, numerical_indices]
        if bool(torch.any(numeric < -numeric_clip)) or bool(
            torch.any(numeric > numeric_clip)
        ):
            raise AssertionError("A numeric feature exceeded the configured clip range.")

    for group in onehot_groups:
        values = attacked_tensor[:, group.start : group.stop]
        is_binary = (values == 0.0) | (values == 1.0)
        if not bool(torch.all(is_binary)) or not bool(
            torch.all(values.sum(dim=1) == 1.0)
        ):
            raise AssertionError(f"Invalid one-hot values in group {group.name!r}.")


def prepare_constrained_input(input_tensor, numerical_indices, numeric_clip):
    """Create the shared attack input with every numeric value inside the domain."""
    constrained = input_tensor.detach().clone()
    if numerical_indices:
        constrained[:, numerical_indices] = torch.clamp(
            constrained[:, numerical_indices],
            min=-numeric_clip,
            max=numeric_clip,
        )
    return constrained


def run_method_attack(
    *,
    model,
    original_tensor,
    initial_binary,
    threshold,
    numerical_indices,
    onehot_groups,
    steps,
    numeric_step,
    numeric_clip,
    method,
    gradient_tolerance=0.0,
    stop_on_state=None,
    model_call_observer=None,
    epsilon=3.0,
    reference_tensor=None,
):
    """Attack a batch, optionally stopping rows via stop_on_state(row, state).

    The callback sees each constrained internal update and returns whether to
    stop that row as a failure. Its history may persist across attack calls.
    model_call_observer receives gradient/success_check events for step inference
    only, excluding the initial and final loss reporting calls.
    Numeric updates are range-clipped, then projected within epsilon of
    reference_tensor (the original input by default). Preserve this reference
    across repeated calls; one-hot categories have no numeric cost constraint.
    """
    if isinstance(method, str):
        method = ATTACK_METHODS[method]

    model.eval()
    original_tensor = original_tensor.detach()
    reference = cost_reference(original_tensor, reference_tensor, numerical_indices,
                               numeric_clip, epsilon)
    attacked = prepare_constrained_input(original_tensor, numerical_indices, numeric_clip)
    for row_index in range(len(attacked)):
        attacked[row_index] = clip_to_cost(attacked[row_index], reference[row_index],
                                          epsilon, numerical_indices)
    targets = initial_binary.detach().float().view(-1)
    row_count = len(attacked)
    device = attacked.device

    successful = torch.zeros(row_count, dtype=torch.bool, device=device)
    stalled = torch.zeros(row_count, dtype=torch.bool, device=device)
    success_step = torch.full((row_count,), -1, dtype=torch.int64, device=device)
    update_count = torch.zeros(row_count, dtype=torch.int64, device=device)
    categorical_updates = torch.zeros(row_count, dtype=torch.int64, device=device)
    numeric_updates = torch.zeros(row_count, dtype=torch.int64, device=device)
    gradient_observations = []
    onehot_gradient_observations = []
    validate_constraints(attacked, numerical_indices, onehot_groups, numeric_clip)
    initial_loss = bce_loss_by_row(model, original_tensor, targets).detach()

    for step in range(1, steps + 1):
        active_rows = torch.where(~successful & ~stalled)[0]
        if active_rows.numel() == 0:
            break

        attack_input = attacked.detach().clone().requires_grad_(True)
        losses = bce_loss_by_row(model, attack_input, targets)
        if model_call_observer is not None:
            model_call_observer("gradient")
        model.zero_grad(set_to_none=True)
        losses[active_rows].sum().backward()
        gradients = attack_input.grad.detach()

        with torch.no_grad():
            for row_tensor in active_rows:
                row_index = int(row_tensor.item())
                for group_observation in inspect_onehot_gradient_groups(
                    attacked[row_index],
                    gradients[row_index],
                    onehot_groups,
                    tolerance=gradient_tolerance,
                ):
                    group_observation.update(
                        {
                            "batch_row_index": row_index,
                            "step": step,
                        }
                    )
                    onehot_gradient_observations.append(group_observation)
                categorical_max, numeric_max = measure_method_gradient_maxima(
                    attacked[row_index],
                    gradients[row_index],
                    numerical_indices,
                    onehot_groups,
                    method,
                )
                observation = {
                    "batch_row_index": row_index,
                    "step": step,
                    "categorical_max_score": categorical_max,
                    "numeric_max_score": numeric_max,
                    "selected_update_score": None,
                    "selected_raw_gradient": None,
                    "selected_kind": None,
                    "selected_feature_index": None,
                    "selected_group": None,
                    "updated": False,
                }
                choice = choose_method_update(
                    attacked[row_index],
                    gradients[row_index],
                    numerical_indices,
                    onehot_groups,
                    numeric_clip,
                    method,
                    numeric_step,
                )
                if choice is None:
                    gradient_observations.append(observation)
                    stalled[row_index] = True
                    continue

                previous = attacked[row_index].clone()
                _apply_choice(attacked[row_index], choice, numeric_step, numeric_clip)
                attacked[row_index] = clip_to_cost(
                    attacked[row_index], reference[row_index], epsilon, numerical_indices
                )
                changed = not torch.equal(previous, attacked[row_index])
                if stop_on_state is not None and stop_on_state(row_index, attacked[row_index]):
                    stalled[row_index] = True
                if not changed:
                    gradient_observations.append(observation)
                    stalled[row_index] = True
                    continue

                selected_feature_index = choice.feature_index
                selected_group = None
                if choice.kind == "categorical":
                    selected_feature_index = (
                        choice.group.start + choice.category_offset
                    )
                    selected_group = choice.group.name
                observation.update(
                    {
                        "selected_update_score": choice.score,
                        "selected_raw_gradient": float(
                            gradients[row_index, selected_feature_index].item()
                        ),
                        "selected_kind": choice.kind,
                        "selected_feature_index": selected_feature_index,
                        "selected_group": selected_group,
                        "updated": True,
                    }
                )
                gradient_observations.append(observation)
                update_count[row_index] += 1
                if choice.kind == "categorical":
                    categorical_updates[row_index] += 1
                else:
                    numeric_updates[row_index] += 1

            validate_constraints(
                attacked, numerical_indices, onehot_groups, numeric_clip
            )
            probabilities = predict_probabilities(model, attacked)
            if model_call_observer is not None:
                model_call_observer("success_check")
            predictions = binary_from_probabilities(probabilities, threshold)
            newly_successful = ~successful & ~stalled & (predictions != initial_binary)
            success_step[newly_successful] = step
            successful |= newly_successful

    final_loss = bce_loss_by_row(model, attacked, targets).detach()
    reasons = [
        "success" if bool(successful[i]) else "stalled" if bool(stalled[i]) else "max_steps"
        for i in range(row_count)
    ]
    return {
        "attacked_tensor": attacked.detach(),
        "initial_loss": initial_loss,
        "attacked_loss": final_loss,
        "successful": successful.detach(),
        "success_step": success_step.detach(),
        "update_count": update_count.detach(),
        "categorical_updates": categorical_updates.detach(),
        "numeric_updates": numeric_updates.detach(),
        "gradient_observations": gradient_observations,
        "onehot_gradient_observations": onehot_gradient_observations,
        "termination_reason": reasons,
    }
