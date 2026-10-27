import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn

import experiments.run_num_only as runner
from ipgd.ipgd_attack.gradient import AttackChoice, OneHotGroup
from ipgd.ipgd_attack.num_only import run_method_attack


def model(weight=1., bias=-1.):
    result = nn.Linear(1, 1)
    with torch.no_grad():
        result.weight.fill_(weight)
        result.bias.fill_(bias)
    return result


class RoundTests(unittest.TestCase):
    def test_cycle_within_call_and_across_calls(self):
        for steps in (1, 10):
            initial = torch.zeros(1, 1)
            history = runner.StateHistory(initial[0])
            choices = [AttackChoice(kind="numeric", score=1, feature_index=0, direction=d)
                       for d in (1., -1.)]
            with patch("ipgd.ipgd_attack.num_only.choose_method_update", side_effect=choices) as choose:
                state = initial
                for _ in range(2 if steps == 1 else 1):
                    result = run_method_attack(
                        model=model(bias=-10), original_tensor=state,
                        initial_binary=torch.tensor([0]), threshold=.5,
                        numerical_indices=[0], onehot_groups=[], steps=steps,
                        numeric_step=.5, numeric_clip=3., method="num-only",
                        stop_on_state=history)
                    state = result["attacked_tensor"]
            self.assertEqual(choose.call_count, 2)
            self.assertEqual(result["termination_reason"], ["stalled"])
            self.assertTrue(torch.equal(initial, state))

    def test_failure_is_local_success_is_frozen_and_counted_once(self):
        class MixedModel(nn.Module):
            def forward(self, values):
                return torch.where(values >= 3., -torch.ones_like(values), values - 2.5)

        inputs = torch.tensor([[3.], [0.]])
        samples, summary, states = runner.evaluate_condition(
            MixedModel(), inputs, torch.tensor([0, 0]), [0], [], .1, 50)
        self.assertEqual(samples.trial_count.tolist(), [1, 3])
        self.assertEqual(samples.success.tolist(), [False, True])
        self.assertEqual(summary["total_trials"], 4)
        self.assertEqual(summary["final_asr"], .5)
        self.assertEqual(summary["stopped_or_cycling_samples"], 1)
        self.assertEqual(summary["mean_attribute_l0_all"], .5)
        self.assertEqual(summary["mean_attribute_l0_success"], 1.)
        self.assertEqual(summary["termination_reason"], "all_finished")
        self.assertLess(states[1].item(), 2.7)
        self.assertTrue(torch.equal(inputs, torch.tensor([[3.], [0.]])))

    def test_no_plateau_and_independent_conditions(self):
        inputs = torch.zeros(1, 1)
        for limit in (50, 100):
            samples, summary, _ = runner.evaluate_condition(
                model(bias=-10), inputs, torch.tensor([0]), [0], [], .0001, limit)
            self.assertEqual(samples.trial_count.item(), limit)
            self.assertEqual(summary["termination_reason"], "max_rounds")
            self.assertEqual(summary["final_asr"], 0)
            self.assertEqual(summary["stopped_or_cycling_samples"], 0)
            self.assertIsNone(summary["mean_attribute_l0_success"])
            self.assertIsNone(summary["mean_model_calls_success"])

    def test_no_candidate_and_unchanged_update_fail(self):
        for weight, initial, alpha in ((0., 0., .1), (1., 1., 1e-9)):
            samples, summary, _ = runner.evaluate_condition(
                model(weight, -10), torch.tensor([[initial]]), torch.tensor([0]),
                [0], [], alpha, 50)
            self.assertEqual(samples.trial_count.item(), 1)
            self.assertEqual(summary["termination_reason"], "all_finished")
            self.assertEqual(summary["stopped_or_cycling_samples"], 1)

    def test_num_only_still_updates_categories(self):
        categorical_model = nn.Linear(2, 1)
        with torch.no_grad():
            categorical_model.weight.copy_(torch.tensor([[0., 2.]]))
            categorical_model.bias.fill_(-1.)
        samples, summary, states = runner.evaluate_condition(
            categorical_model, torch.tensor([[1., 0.]]), torch.tensor([0]), [],
            [OneHotGroup("cat", 0, 2, ("a", "b"))], .03, 50)
        self.assertTrue(torch.equal(states, torch.tensor([[0., 1.]])))
        self.assertEqual(summary["final_asr"], 1.)
        self.assertEqual(summary["stopped_or_cycling_samples"], 0)
        self.assertEqual(samples.attribute_l0.item(), 1)

    def test_exact_history_is_sample_local(self):
        a = runner.StateHistory(torch.tensor([0.]))
        b = runner.StateHistory(torch.tensor([0.]))
        value = torch.tensor([1e-9])
        self.assertFalse(a(0, value))
        self.assertFalse(b(0, value))
        self.assertTrue(a(0, value))
        self.assertTrue(a(0, torch.tensor([-0.])))

    def test_model_calls_exclude_loss_reporting_across_rounds(self):
        network = model(bias=-10)
        actual_calls = []
        hook = network.register_forward_pre_hook(lambda *args: actual_calls.append(1))
        try:
            samples, summary, _ = runner.evaluate_condition(
                network, torch.zeros(1, 1), torch.tensor([0]), [0], [], .0001, 2)
        finally:
            hook.remove()
        self.assertEqual(len(actual_calls), 44)
        self.assertEqual(samples.model_call_count.tolist(), [40])
        self.assertEqual(summary["total_model_calls"], 40)
        self.assertEqual(summary["mean_model_calls_all"], 40)
        self.assertIsNone(summary["mean_model_calls_success"])

    def test_model_calls_for_early_success_and_stall(self):
        for network, expected_success in ((model(), True), (model(0.), False)):
            samples, summary, _ = runner.evaluate_condition(
                network, torch.zeros(1, 1), torch.tensor([0]), [0], [], 2., 50)
            self.assertEqual(samples.success.tolist(), [expected_success])
            self.assertEqual(samples.model_call_count.tolist(), [2])
            self.assertEqual(summary["total_model_calls"], 2)

    def test_runner_extends_inputs_until_success_target_and_saves_failures(self):
        def attack(**kw):
            failed = kw["original_tensor"][0, 0] == 3.
            # Different call counts verify both denominators and batch weighting.
            for _ in range(2 if failed else 5):
                kw["model"](kw["original_tensor"])
                kw["model_call_observer"]("gradient")
            return {
                "attacked_tensor": kw["original_tensor"],
                "successful": kw["original_tensor"][:, 0] != 3.,
                "termination_reason": ["stalled" if failed else "success"],
            }

        with tempfile.TemporaryDirectory() as directory:
            args = runner.parse_args(["--output-dir", directory])
            self.assertEqual(args.target_successes, 1000)
            self.assertEqual(args.attack_steps, 10)
            args.datasets = ["adult"]
            args.target_successes = 2
            with (
                patch.object(runner.base, "load_saved_artifacts", return_value=(
                    model(), None, None, {"input_dim": 1})),
                patch.object(runner.base, "build_feature_layout", return_value=([0], [])),
                patch.object(runner.base, "extract_dataset_split", return_value=(None, None)),
                patch.object(runner.base, "build_structure_constraints", return_value={}),
                patch.object(runner.base, "random_init_under_structure_constraint",
                             side_effect=[torch.tensor([3.]), torch.zeros(1), torch.zeros(1)]) as generate,
                patch.object(runner, "evaluate_condition", wraps=runner.evaluate_condition) as evaluate,
                patch.object(runner, "run_method_attack", side_effect=attack),
            ):
                output = runner.run_experiment(args)
            self.assertEqual(generate.call_count, 3)
            self.assertEqual(evaluate.call_count, 20)
            summaries = pd.read_csv(output / "adult/summary.csv")
            samples = pd.read_csv(output / "adult/samples.csv")
            self.assertEqual(len(summaries), 10)
            self.assertTrue((summaries.evaluated_rows == 3).all())
            self.assertTrue((summaries.successful_rows == 2).all())
            self.assertTrue((summaries.final_asr == 2 / 3).all())
            self.assertTrue((summaries.stopped_or_cycling_samples == 1).all())
            self.assertTrue((summaries.termination_reason == "target_successes").all())
            self.assertTrue((summaries.total_model_calls == 12).all())
            self.assertTrue((summaries.mean_model_calls_all == 4).all())
            self.assertTrue((summaries.mean_model_calls_success == 5).all())
            self.assertEqual(len(samples), 30)
            for _, condition in samples.groupby(["alpha", "max_rounds"]):
                self.assertEqual(condition.input_id.tolist(), [0, 1, 2])
                self.assertEqual(condition.success.tolist(), [False, True, True])
                self.assertEqual(condition.model_call_count.tolist(), [2, 5, 5])
            saved = torch.load(output / "adult/inputs.pt", weights_only=True)
            self.assertEqual(saved["inputs"].flatten().tolist(), [3., 0., 0.])
            for alpha in runner.ALPHAS:
                for limit in runner.ROUND_LIMITS:
                    states = torch.load(
                        output / f"adult/states_alpha_{alpha:g}_rounds_{limit}.pt",
                        weights_only=True)
                    self.assertEqual(len(states), 3)



if __name__ == "__main__":
    unittest.main()
