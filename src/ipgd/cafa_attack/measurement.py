"""Optional telemetry for the actual Sparse TabPGD implementation."""

from dataclasses import dataclass, field

from ipgd.cafa_attack.sparse_tabpgd import sparse_tabpgd


CALL_KEYS = (
    "initial_gradient_calls", "initial_success_check_calls",
    "importance_gradient_calls", "sparse_gradient_calls", "sparse_success_check_calls",
)


@dataclass
class AttackMeasurement:
    calls: dict = field(default_factory=lambda: dict.fromkeys(CALL_KEYS, 0))
    last_candidate: object = None

    def observe(self, phase, event, candidate):
        self.calls[f"{phase}_{event}_calls"] += 1
        if candidate is not None:
            self.last_candidate = candidate.detach().clone()


def measured_sparse_tabpgd(*, measurement, **kwargs):
    return sparse_tabpgd(**kwargs, observer=measurement.observe)
