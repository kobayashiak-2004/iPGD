import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import torch
from torch import nn
from ipgd.constraints import clip_to_cost
from ipgd.cafa_attack.tabpgd import clip_to_cost as tabpgd_clip
from ipgd.ipgd_attack.num_only import run_method_attack
from ipgd.ipgd_attack.gradient import constrained_gradient_attack
from ipgd.preprocessing import OneHotGroup
from experiments.run_num_only import evaluate_condition


def network(weights, bias):
    model = nn.Linear(len(weights), 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([weights], dtype=torch.float32))
        model.bias.fill_(bias)
    return model


def attack(model, values, numeric=None, groups=None, **kwargs):
    values = torch.tensor(values, dtype=torch.float32)
    args = dict(model=model, original_tensor=values,
                initial_binary=torch.zeros(len(values), dtype=torch.long), threshold=.5,
                numerical_indices=list(range(values.shape[1])) if numeric is None else numeric,
                onehot_groups=[] if groups is None else groups,
                steps=20, numeric_step=2., numeric_clip=3., method="num-only")
    args.update(kwargs)
    return run_method_attack(**args)


class CostClipTests(unittest.TestCase):
    def test_uses_same_projection_as_tabpgd(self):
        self.assertIs(clip_to_cost, tabpgd_clip)
        reference = torch.tensor([-2., 2., 1., 0.])
        candidate = torch.tensor([3., -3., 0., 1.])
        self.assertTrue(torch.equal(clip_to_cost(candidate, reference, 3., [0, 1]),
                                    torch.tensor([1., -1., 0., 1.])))

    def test_positive_and_negative_cost_boundaries_before_success_check(self):
        for sign in (1., -1.):
            states = []
            model = network([sign], -2.)
            result = attack(model, [[-2. * sign]],
                            stop_on_state=lambda _, state: states.append(state.clone()) or False)
            self.assertEqual(result["attacked_tensor"].item(), sign)
            self.assertFalse(result["successful"].item())
            self.assertEqual(result["termination_reason"], ["stalled"])
            self.assertEqual(result["numeric_updates"].item(), 2)
            self.assertTrue(all(abs(s.item() + 2. * sign) <= 3. for s in states))

    def test_value_range_still_applies(self):
        result = attack(network([1.], -10.), [[2.5]], numeric_step=10.)
        self.assertEqual(result["attacked_tensor"].item(), 3.)

    def test_budget_is_per_row_and_reference_is_not_modified(self):
        reference = torch.tensor([[-2.], [2.]])
        before = reference.clone()
        result = attack(network([1.], -10.), [[0.], [2.]], reference_tensor=reference)
        self.assertTrue(torch.equal(result["attacked_tensor"], torch.tensor([[1.], [3.]])))
        self.assertTrue(torch.equal(reference, before))

    def test_rounds_keep_initial_reference_and_stop_after_projection(self):
        inputs = torch.tensor([[-2.]])
        samples, summary, states = evaluate_condition(network([1.], -2.), inputs,
                                                       torch.tensor([0]), [0], [], 2., 50)
        self.assertEqual(states.item(), 1.)
        self.assertFalse(samples.success.item())
        self.assertEqual(samples.trial_count.item(), 3)
        self.assertEqual(summary["stopped_or_cycling_samples"], 1)
        self.assertEqual(inputs.item(), -2.)

    def test_zero_numeric_budget_does_not_restrict_category_changes(self):
        result = attack(network([0., 0., 2.], -1.), [[0., 1., 0.]], numeric=[0],
                        groups=[OneHotGroup("cat", 1, 3, ("a", "b"))], epsilon=0.)
        self.assertTrue(result["successful"].item())
        self.assertTrue(torch.equal(result["attacked_tensor"], torch.tensor([[0., 0., 1.]])))
        numeric = attack(network([1.], -1.), [[0.]], epsilon=0.)
        self.assertEqual(numeric["attacked_tensor"].item(), 0.)
        self.assertEqual(numeric["termination_reason"], ["stalled"])

    def test_gradient_entry_point_also_respects_budget(self):
        result = constrained_gradient_attack(
            network([1.], -2.), torch.tensor([[-2.]]), torch.tensor([0]), .5,
            [0], [], 20, 2., 3.)
        self.assertEqual(result["attacked_tensor"].item(), 1.)
        self.assertEqual(result["flipped_count"], 0)
        self.assertEqual(result["numeric_updates"].item(), 2)
        self.assertTrue(result["stalled"])

    def test_invalid_cost_arguments_rejected(self):
        for epsilon in (-1., float("nan"), float("inf")):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                attack(network([1.], -10.), [[0.]], epsilon=epsilon)
        for reference in (torch.zeros(2, 1), torch.tensor([[float("nan")]]), torch.tensor([[4.]])):
            with self.assertRaises(ValueError):
                attack(network([1.], -10.), [[0.]], reference_tensor=reference)


if __name__ == "__main__":
    unittest.main()
