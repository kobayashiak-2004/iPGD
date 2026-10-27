import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest

import torch
from torch import nn

from ipgd.ipgd_attack.gradient import OneHotGroup
from ipgd.ipgd_attack.num_only import (
    ATTACK_METHODS,
    choose_method_update,
    inspect_onehot_gradient_groups,
    measure_method_gradient_maxima,
    prepare_constrained_input,
    run_method_attack,
    validate_constraints,
)


class LinearBinaryModel(nn.Module):
    def __init__(self, weights, bias=0.0):
        super().__init__()
        self.linear = nn.Linear(len(weights), 1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([weights], dtype=torch.float32))
            self.linear.bias.fill_(bias)

    def forward(self, values):
        return self.linear(values)


class CandidateSelectionTests(unittest.TestCase):
    def test_detects_all_negative_group_that_turns_positive_after_adjustment(self):
        group = OneHotGroup("category", 0, 3, ("active", "better", "worse"))
        observations = inspect_onehot_gradient_groups(
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([-5.0, -2.0, -7.0]),
            [group],
        )

        observation = observations[0]
        self.assertTrue(observation["all_raw_negative"])
        self.assertTrue(observation["active_raw_negative"])
        self.assertTrue(observation["gradient_reversal"])
        self.assertTrue(observation["active_negative_adjustment_opportunity"])
        self.assertEqual(observation["naive_positive_choice_count"], 0)
        self.assertEqual(observation["enhanced_positive_choice_count"], 1)
        self.assertEqual(observation["newly_positive_choice_count"], 1)
        self.assertEqual(observation["negative_to_positive_choice_count"], 1)
        self.assertEqual(observation["reversal_positive_choice_count"], 1)
        self.assertEqual(observation["best_nonactive_category"], "better")
        self.assertEqual(observation["best_adjusted_gradient"], 3.0)

    def test_all_negative_group_without_positive_adjustment_is_not_reversal(self):
        group = OneHotGroup("category", 0, 3, ("active", "a", "b"))
        observation = inspect_onehot_gradient_groups(
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([-1.0, -2.0, -3.0]),
            [group],
        )[0]

        self.assertTrue(observation["all_raw_negative"])
        self.assertFalse(observation["gradient_reversal"])
        self.assertEqual(observation["enhanced_positive_choice_count"], 0)

    def test_active_negative_group_is_analyzed_when_other_gradient_is_positive(self):
        group = OneHotGroup("category", 0, 3, ("active", "raw-positive", "new"))
        observation = inspect_onehot_gradient_groups(
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([-3.0, 2.0, -1.0]),
            [group],
        )[0]

        self.assertTrue(observation["active_raw_negative"])
        self.assertFalse(observation["all_raw_negative"])
        self.assertTrue(observation["active_negative_adjustment_opportunity"])
        self.assertEqual(observation["naive_positive_choice_count"], 1)
        self.assertEqual(observation["enhanced_positive_choice_count"], 2)
        self.assertEqual(observation["newly_positive_choice_count"], 1)
        self.assertEqual(observation["negative_to_positive_choice_count"], 1)

    def test_group_with_positive_raw_gradient_is_outside_reversal_target(self):
        group = OneHotGroup("category", 0, 2, ("active", "other"))
        observation = inspect_onehot_gradient_groups(
            torch.tensor([1.0, 0.0]),
            torch.tensor([-5.0, 2.0]),
            [group],
        )[0]

        self.assertFalse(observation["all_raw_negative"])
        self.assertFalse(observation["gradient_reversal"])
        self.assertEqual(observation["naive_positive_choice_count"], 1)

    def test_fully_naive_uses_largest_signed_numeric_gradient(self):
        values = torch.tensor([0.0, 0.0])
        gradient = torch.tensor([-5.0, 2.0])

        naive = choose_method_update(
            values, gradient, [0, 1], [], 3.0, ATTACK_METHODS["fully-naive"]
        )
        proposed = choose_method_update(
            values, gradient, [0, 1], [], 3.0, ATTACK_METHODS["proposed"]
        )

        self.assertEqual(naive.feature_index, 1)
        self.assertEqual(naive.direction, 1.0)
        self.assertEqual(proposed.feature_index, 0)
        self.assertEqual(proposed.direction, -1.0)

    def test_fully_naive_stay_excludes_group_and_uses_next_group(self):
        groups = [
            OneHotGroup("first", 0, 2, ("a", "b")),
            OneHotGroup("second", 2, 4, ("a", "b")),
        ]
        values = torch.tensor([1.0, 0.0, 1.0, 0.0])
        gradient = torch.tensor([100.0, 10.0, 0.0, 5.0])

        naive = choose_method_update(
            values, gradient, [], groups, 3.0, ATTACK_METHODS["fully-naive"]
        )
        proposed = choose_method_update(
            values, gradient, [], groups, 3.0, ATTACK_METHODS["proposed"]
        )

        self.assertEqual(naive.group.name, "second")
        self.assertEqual(naive.score, 5.0)
        self.assertEqual(proposed.group.name, "second")
        self.assertEqual(proposed.score, 5.0)

    def test_fully_naive_stay_group_falls_back_to_numeric_candidate(self):
        group = OneHotGroup("category", 1, 3, ("a", "b"))
        choice = choose_method_update(
            torch.tensor([0.0, 1.0, 0.0]),
            torch.tensor([2.0, 10.0, 5.0]),
            [0],
            [group],
            3.0,
            ATTACK_METHODS["fully-naive"],
        )

        self.assertEqual(choice.kind, "numeric")
        self.assertEqual(choice.feature_index, 0)

    def test_clipped_best_numeric_candidate_is_skipped(self):
        choice = choose_method_update(
            torch.tensor([3.0, 0.0]),
            torch.tensor([10.0, 2.0]),
            [0, 1],
            [],
            3.0,
            ATTACK_METHODS["fully-naive"],
        )
        self.assertEqual(choice.feature_index, 1)

    def test_gradient_maxima_follow_each_methods_scoring_rule(self):
        values = torch.tensor([0.0, 0.0, 1.0, 0.0])
        gradient = torch.tensor([-5.0, 2.0, -10.0, -2.0])
        groups = [OneHotGroup("category", 2, 4, ("a", "b"))]

        proposed = measure_method_gradient_maxima(
            values, gradient, [0, 1], groups, ATTACK_METHODS["proposed"]
        )
        naive = measure_method_gradient_maxima(
            values, gradient, [0, 1], groups, ATTACK_METHODS["fully-naive"]
        )

        self.assertEqual(proposed, (8.0, 5.0))
        self.assertEqual(naive, (-2.0, 2.0))


class AttackLoopTests(unittest.TestCase):
    def test_fully_naive_updates_positive_direction_and_stops_after_success(self):
        model = LinearBinaryModel([1.0], bias=-0.2)
        original = torch.tensor([[0.0]])
        initial_binary = torch.tensor([0])

        result = run_method_attack(
            model=model,
            original_tensor=original,
            initial_binary=initial_binary,
            threshold=0.5,
            numerical_indices=[0],
            onehot_groups=[],
            steps=5,
            numeric_step=0.5,
            numeric_clip=3.0,
            method="fully-naive",
        )

        self.assertEqual(result["attacked_tensor"].item(), 0.5)
        self.assertEqual(result["update_count"].item(), 1)
        self.assertEqual(result["categorical_updates"].item(), 0)
        self.assertEqual(result["numeric_updates"].item(), 1)
        self.assertEqual(result["success_step"].item(), 1)
        self.assertEqual(result["termination_reason"], ["success"])
        observation = result["gradient_observations"][0]
        self.assertTrue(observation["updated"])
        self.assertEqual(observation["selected_kind"], "numeric")
        self.assertAlmostEqual(
            observation["selected_update_score"],
            observation["selected_raw_gradient"],
        )

    def test_nonpositive_naive_candidates_stall(self):
        model = LinearBinaryModel([-1.0])
        original = torch.tensor([[0.0]])
        result = run_method_attack(
            model=model,
            original_tensor=original,
            initial_binary=torch.tensor([0]),
            threshold=0.5,
            numerical_indices=[0],
            onehot_groups=[],
            steps=3,
            numeric_step=0.5,
            numeric_clip=3.0,
            method="fully-naive",
        )

        self.assertEqual(result["update_count"].item(), 0)
        self.assertEqual(result["termination_reason"], ["stalled"])

    def test_constraint_validator_accepts_exact_one_hot_and_clipped_numeric(self):
        values = torch.tensor([[3.0, 0.0, 1.0], [-3.0, 1.0, 0.0]])
        validate_constraints(
            values,
            numerical_indices=[0],
            onehot_groups=[OneHotGroup("cat", 1, 3, ("a", "b"))],
            numeric_clip=3.0,
        )

    def test_initial_numeric_values_are_clipped_for_every_method(self):
        original = torch.tensor([[4.0, -5.0, 1.0, 0.0]])
        constrained = prepare_constrained_input(original, [0, 1], 3.0)
        self.assertTrue(torch.equal(constrained, torch.tensor([[3.0, -3.0, 1.0, 0.0]])))
        self.assertTrue(torch.equal(original, torch.tensor([[4.0, -5.0, 1.0, 0.0]])))


if __name__ == "__main__":
    unittest.main()
