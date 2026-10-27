"""Select frozen original attributes; delegate adversarial search to TabPGD."""

from numbers import Integral

from ipgd.cafa_attack.tabpgd import compute_input_gradient, tabpgd


def sparse_tabpgd(
    x, y, model, epsilon, alpha, max_iter, max_sparse_iter,
    structure_constraints, numeric_attributes, onehot_groups, *, observer=None,
    initial_candidate=None,
):
    """Return the last successful sample, stopping at the first failed freeze."""
    if (not isinstance(max_sparse_iter, Integral)
            or isinstance(max_sparse_iter, bool) or max_sparse_iter < 0):
        raise ValueError("max_sparse_iter must be a nonnegative integer.")
    frozen_attributes = set()

    def attack(frozen):
        phase = "sparse" if frozen else "initial"
        telemetry = {} if observer is None else {
            "observer": lambda event, candidate: observer(phase, event, candidate)
        }
        if not frozen and initial_candidate is not None:
            telemetry["initial_candidate"] = initial_candidate
        return tabpgd(
            x=x, y=y, model=model, epsilon=epsilon, alpha=alpha,
            max_iter=max_iter, structure_constraints=structure_constraints,
            frozen_features=frozen, numeric_attributes=numeric_attributes,
            onehot_groups=onehot_groups, **telemetry,
        )

    x_adv = attack(frozen_attributes)
    if x_adv is None:
        return None

    for _ in range(max_sparse_iter):
        if len(frozen_attributes) == len(numeric_attributes) + len(onehot_groups):
            break
        delta = x_adv - x
        gradient = compute_input_gradient(model, x_adv, y)
        if observer is not None:
            observer("importance", "gradient", None)
        importance = {}
        for attribute, index in numeric_attributes.items():
            if attribute not in frozen_attributes:
                importance[attribute] = (gradient[index] * delta[index]).item()
        for attribute, group in onehot_groups.items():
            if attribute not in frozen_attributes:
                importance[attribute] = (gradient[group] * delta[group]).sum().item()
        selected_attribute = min(importance, key=importance.get)
        new_frozen_attributes = frozen_attributes | {selected_attribute}
        new_x_adv = attack(new_frozen_attributes)
        if new_x_adv is None:
            return x_adv
        frozen_attributes = new_frozen_attributes
        x_adv = new_x_adv
    return x_adv
