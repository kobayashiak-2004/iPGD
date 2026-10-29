import math
import torch


def clip_to_cost(x_adv, x, epsilon, numeric_features=None):
    """Bound numeric perturbations relative to x, without clipping one-hot bits."""
    indices = list(range(x.numel())) if numeric_features is None else list(numeric_features)
    result = x_adv.detach().clone()
    result[indices] = torch.maximum(
        torch.minimum(result[indices], x[indices] + epsilon), x[indices] - epsilon
    )
    return result


def cost_reference(original_tensor, reference_tensor, numerical_indices, numeric_clip, epsilon):
    """Keep a detached, immutable original input for the numeric cost budget."""
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative.")
    reference = original_tensor if reference_tensor is None else reference_tensor
    if not isinstance(reference, torch.Tensor) or reference.shape != original_tensor.shape:
        raise ValueError("reference_tensor must have the same shape as original_tensor.")
    reference = reference.detach().to(device=original_tensor.device, dtype=original_tensor.dtype).clone()
    if not bool(torch.isfinite(reference).all()):
        raise ValueError("reference_tensor must contain only finite values.")
    if numerical_indices and bool((reference[:, numerical_indices].abs() > numeric_clip).any()):
        raise ValueError("Numeric reference values must lie within the numeric range.")
    return reference
