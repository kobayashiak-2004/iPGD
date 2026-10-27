"""TabPGD with frozen features for the repository's binary-logit models.

Inputs are single preprocessed floating-point vectors. ``structure_constraints``
contains a ``sample`` callable returning a newly generated, preprocessed vector;
dataset fitting belongs to the experiment layer.
"""

from collections.abc import Mapping
from contextlib import contextmanager
import math
from numbers import Integral

import torch

from ipgd.ipgd_attack.gradient import (
    bce_loss_by_row,
    binary_from_probabilities,
    predict_probabilities,
)
from ipgd.ipgd_attack.num_only import prepare_constrained_input


@contextmanager
def _evaluation_mode(model):
    # Preserve even mixed train/eval modes, and never clear parameter gradients.
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


def compute_input_gradient(model, x, y):
    """Differentiate the existing BCE loss only with respect to the input."""
    with _evaluation_mode(model), torch.enable_grad():
        attack_input = x.detach().clone().requires_grad_(True)
        target = torch.as_tensor(y, dtype=x.dtype, device=x.device).reshape(1)
        loss = bce_loss_by_row(model, attack_input.unsqueeze(0), target).sum()
        gradient, = torch.autograd.grad(loss, attack_input)
    return gradient.detach()


def predict(model, x):
    """Use the existing binary decision rule (probability >= 0.5)."""
    with _evaluation_mode(model):
        probabilities = predict_probabilities(model, x.unsqueeze(0))
        return int(binary_from_probabilities(probabilities, 0.5).item())


def clip_to_range(x_adv, numeric_features=None):
    """Clip standardized numeric values to [-3, 3] using the existing helper."""
    indices = list(range(x_adv.numel())) if numeric_features is None else list(numeric_features)
    return prepare_constrained_input(x_adv.unsqueeze(0), indices, 3.0).squeeze(0)


def clip_to_cost(x_adv, x, epsilon, numeric_features=None):
    """Bound numeric perturbations relative to x, without clipping one-hot bits."""
    indices = list(range(x.numel())) if numeric_features is None else list(numeric_features)
    result = x_adv.detach().clone()
    result[indices] = torch.maximum(
        torch.minimum(result[indices], x[indices] + epsilon), x[indices] - epsilon
    )
    return result


def _validate_vector(x, numeric_features, onehot_groups):
    if not isinstance(x, torch.Tensor) or x.ndim != 1 or not x.is_floating_point():
        raise ValueError("x must be a one-dimensional floating-point tensor.")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("x must contain only finite values.")
    indices = list(numeric_features)
    for group in onehot_groups:
        if not group:
            raise ValueError("one-hot groups must not be empty.")
        indices.extend(group)
    if any(not isinstance(i, Integral) or isinstance(i, bool) for i in indices):
        raise ValueError("Feature indices must be integers.")
    if len(indices) != len(set(indices)) or set(indices) != set(range(x.numel())):
        raise ValueError("Numeric features and one-hot groups must partition the input.")
    for group in onehot_groups:
        values = x[group]
        if not bool(((values == 0) | (values == 1)).all()) or values.sum() != 1:
            raise ValueError("Each categorical attribute must be a valid one-hot vector.")


def random_init_under_structure_constraint(dataset, epsilon, structure_constraints):
    """Generate a fresh vector from supplied statistics, never sample a data row.

    ``dataset`` is the reference vector x, as in the specification's main loop.
    Numeric draws are bounded to [-epsilon, epsilon] in standardized space;
    the original-relative cost constraint is applied after updates in tabpgd.
    """
    numeric = structure_constraints["numeric_features"]
    groups = structure_constraints["onehot_groups"]
    generated = structure_constraints["sample"]()
    generated = torch.as_tensor(generated, dtype=dataset.dtype, device=dataset.device)
    if generated.shape != dataset.shape:
        raise ValueError("The initializer must return one vector with the same shape as x.")
    _validate_vector(generated, numeric, groups)
    generated = generated.detach().clone()
    generated[numeric] = generated[numeric].clamp(-epsilon, epsilon)
    return clip_to_range(generated, numeric)


def _resolve_layout(numeric_features, numeric_attributes, onehot_groups, frozen_features):
    if numeric_attributes is not None:
        if numeric_features is not None:
            raise ValueError("Specify numeric_features or numeric_attributes, not both.")
        if not isinstance(onehot_groups, Mapping):
            raise ValueError("Named numeric attributes require named one-hot groups.")
        if set(numeric_attributes) & set(onehot_groups):
            raise ValueError("Numeric and categorical attribute names must be distinct.")
        numeric = list(numeric_attributes.values())
        groups = [list(group) for group in onehot_groups.values()]
        attributes = {name: [index] for name, index in numeric_attributes.items()}
        attributes.update({name: list(group) for name, group in onehot_groups.items()})
        unknown = set(frozen_features) - attributes.keys()
        if unknown:
            raise ValueError(f"Unknown frozen attributes: {unknown}")
        frozen = [index for name in frozen_features for index in attributes[name]]
    else:
        if numeric_features is None or onehot_groups is None:
            raise ValueError("numeric_features and onehot_groups are required.")
        numeric = list(numeric_features)
        source = onehot_groups.values() if isinstance(onehot_groups, Mapping) else onehot_groups
        groups = [list(group) for group in source]
        frozen = list(frozen_features)
    return numeric, groups, frozen


def tabpgd(
    x, y, model, epsilon, alpha, max_iter, structure_constraints,
    frozen_features, numeric_features=None, onehot_groups=None, *,
    numeric_attributes=None, observer=None, initial_candidate=None,
):
    """Return the first successful adversarial vector, or None after max_iter.

    Supports the index API in the Frozen Features specification and the named
    attribute API in the Sparse specification. Freeze categorical groups whole.
    An optional initial_candidate starts exploration while x remains the
    constraint and frozen-feature reference. Gradient accumulators start fresh.
    """
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative.")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative.")
    if not isinstance(max_iter, Integral) or isinstance(max_iter, bool) or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer.")
    numeric, groups, frozen = _resolve_layout(
        numeric_features, numeric_attributes, onehot_groups, frozen_features
    )
    _validate_vector(x, numeric, groups)
    if any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 or i >= x.numel() for i in frozen):
        raise ValueError("Frozen feature indices are out of range or not integers.")
    for group in groups:
        overlap = set(group) & set(frozen)
        if overlap and overlap != set(group):
            raise ValueError("Freeze a complete one-hot group, not individual bits.")
    if bool((x[numeric].abs() > 3).any()):
        raise ValueError("Numeric input must lie in [-3, 3] before attacking.")
    target = torch.as_tensor(y, device=x.device)
    if target.numel() != 1 or target.item() not in (0, 1):
        raise ValueError("y must be a single binary label (0 or 1).")
    x = x.detach()
    constraints = dict(structure_constraints)
    constraints.update(numeric_features=numeric, onehot_groups=groups)
    if initial_candidate is None:
        x_adv = random_init_under_structure_constraint(x, epsilon, constraints)
    else:
        x_adv = torch.as_tensor(initial_candidate, dtype=x.dtype, device=x.device)
        if x_adv.shape != x.shape:
            raise ValueError("initial_candidate must have the same shape as x.")
        _validate_vector(x_adv, numeric, groups)
        x_adv = clip_to_cost(clip_to_range(x_adv, numeric), x, epsilon, numeric)
        x_adv[frozen] = x[frozen]
    categorical_gradient_acc = torch.zeros_like(x_adv)

    for _ in range(max_iter):
        gradient = compute_input_gradient(model, x_adv, y)
        if observer is not None:
            observer("gradient", None)
        x_temp = x_adv + alpha * gradient.sign()
        for group in groups:
            categorical_gradient_acc[group] += gradient[group]
        x_adv[numeric] = x_temp[numeric]
        for group in groups:
            selected = group[int(categorical_gradient_acc[group].argmax().item())]
            x_adv[group] = 0
            x_adv[selected] = 1
        x_adv[frozen] = x[frozen]
        x_adv = clip_to_range(x_adv, numeric)
        x_adv = clip_to_cost(x_adv, x, epsilon, numeric)
        prediction = predict(model, x_adv)
        if observer is not None:
            observer("success_check", x_adv)
        if prediction != target.item():
            return x_adv
    return None
