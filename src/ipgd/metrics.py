import torch

def _attribute_l0(original, attacked, numerical_indices, onehot_groups):
    changed = torch.zeros(len(original), dtype=torch.int64, device=original.device)
    for index in numerical_indices:
        changed += (attacked[:, index] != original[:, index]).to(torch.int64)
    for group in onehot_groups:
        before = original[:, group.start : group.stop]
        after = attacked[:, group.start : group.stop]
        changed += torch.any(before != after, dim=1).to(torch.int64)
    return changed


def attribute_changes(original, candidate, numeric_attributes, onehot_groups):
    """Exact numeric inequality and one count per original categorical attribute."""
    return sum(int(original[i] != candidate[i]) for i in numeric_attributes.values()) + sum(
        int(torch.any(original[group] != candidate[group])) for group in onehot_groups.values()
    )
