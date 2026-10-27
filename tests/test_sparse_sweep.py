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

from ipgd.cafa_attack.measurement import AttackMeasurement, measured_sparse_tabpgd
from ipgd.cafa_attack.sparse_tabpgd import sparse_tabpgd
from ipgd.cafa_attack.tabpgd import tabpgd
from experiments.run_sparse_sweep import attribute_changes, parse_args, run_experiment, run_trial, summarize
from ipgd.preprocessing import build_preprocessor


class SparseSweepTests(unittest.TestCase):
    def test_instrumentation_matches_original_without_changing_globals(self):
        model = nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0., 1.]]))
            model.bias.fill_(-.5)
        arguments = dict(
            x=torch.zeros(2), y=0, model=model, epsilon=3., alpha=.1,
            max_iter=5, max_sparse_iter=5,
            structure_constraints={"sample": lambda: torch.ones(2)},
            numeric_attributes={"a": 0, "b": 1}, onehot_groups={},
        )
        namespaces = [(function.__globals__, dict(function.__globals__))
                      for function in (tabpgd, sparse_tabpgd)]
        expected = sparse_tabpgd(**arguments)
        actual = measured_sparse_tabpgd(measurement=AttackMeasurement(), **arguments)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for namespace, before in namespaces:
            self.assertEqual(namespace.keys(), before.keys())
            for name, value in before.items():
                self.assertIs(namespace[name], value)

    def test_calls_include_failed_freeze_and_measure_returned_candidate(self):
        model = nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0., 1.]]))
            model.bias.fill_(-0.5)
        forwards = []
        hook = model.register_forward_hook(lambda *args: forwards.append(1))
        record, candidate = run_trial(model, torch.zeros(2), 0,
                                     {"sample": lambda: torch.ones(2)},
                                     {"irrelevant": 0, "essential": 1}, {}, .1)
        hook.remove()
        self.assertTrue(record["success"])
        self.assertEqual(record["attribute_changes"], 1)
        self.assertEqual(candidate[0], 0)
        self.assertGreater(candidate[1], .5)
        self.assertEqual(record["initial_gradient_calls"], 1)
        self.assertEqual(record["initial_success_check_calls"], 1)
        self.assertEqual(record["importance_gradient_calls"], 2)
        self.assertEqual(record["sparse_gradient_calls"], 6)
        self.assertEqual(record["sparse_success_check_calls"], 6)
        self.assertEqual(record["attack_model_calls"], 16)
        self.assertEqual(len(forwards), record["attack_model_calls"])

    def test_initial_failure_keeps_candidate_and_counts_all_five_steps(self):
        model = nn.Linear(1, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(-1)
        record, candidate = run_trial(model, torch.zeros(1), 0,
                                     {"sample": lambda: torch.ones(1)}, {"n": 0}, {}, .1)
        self.assertFalse(record["success"])
        self.assertEqual(record["attribute_changes"], 1)
        self.assertEqual(record["attack_model_calls"], 10)
        self.assertEqual(record["importance_gradient_calls"], 0)
        self.assertEqual(candidate.item(), 1)

    def test_exact_numeric_changes_and_categorical_group(self):
        x = torch.tensor([0., 1., 0.])
        candidate = torch.tensor([1e-12, 0., 1.])
        self.assertEqual(attribute_changes(x, candidate, {"n": 0}, {"c": [1, 2]}), 2)

    def test_end_to_end_no_correctness_filter_and_fixed_inputs(self):
        rows = pd.DataFrame({"n": [-2., -1., 1., 2.], "c": ["a"] * 4}, index=[10, 20, 30, 40])
        preprocessor = build_preprocessor(["c"], ["n"])
        preprocessor.fit(rows)
        model = nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(-1)
        checkpoint = {"input_dim": 2, "numerical_columns": ["n"], "categorical_columns": ["c"]}
        # Every input is misclassified: selection must nevertheless keep all four.
        labels = pd.Series(1, index=rows.index)
        with tempfile.TemporaryDirectory() as directory, patch(
            "experiments.run_sparse_sweep.load_saved_artifacts",
            return_value=(model, preprocessor, object(), checkpoint),
        ), patch("experiments.run_sparse_sweep.extract_dataset_split", return_value=(rows, labels)), patch(
            "experiments.run_sparse_sweep.perf_counter", side_effect=range(48),
        ):
            output = run_experiment(parse_args([
                "--datasets", "adult", "--sample-size", "4",
                "--alphas", ".1", ".2", "--output-dir", directory,
            ]))
            combined = pd.read_csv(output / "adult/trials.csv")
            frames = [combined.loc[combined.alpha == a] for a in (.1, .2)]
            self.assertEqual(len(combined), 24)
            summary = pd.read_csv(output / "adult/summary.csv")
            self.assertEqual(summary.alpha.tolist(), [.1] * 3 + [.2] * 3)
            self.assertEqual(combined.attack_seconds.tolist(), [1.] * 24)
            self.assertEqual(summary.cumulative_attack_seconds.tolist(), [4., 8., 12.] * 2)
            self.assertEqual(summary.attack_model_calls.tolist(), [40, 80, 120] * 2)
            self.assertEqual({p.name for p in (output / "adult").iterdir()},
                             {"summary.csv", "trials.csv"})
            self.assertEqual(set(combined.columns), {
                "alpha", "input_id", "round", "baseline_prediction", "success", "attribute_changes",
                "mean_cumulative_attack_model_calls",
                "attack_seconds",
                "initial_gradient_calls", "initial_success_check_calls",
                "importance_gradient_calls", "sparse_gradient_calls", "sparse_success_check_calls",
                "success_check_calls", "attack_model_calls", "attack_number", "cumulative_asr",
                "cumulative_mean_attribute_changes_all", "cumulative_mean_attribute_changes_success",
                "cumulative_success_check_calls", "cumulative_attack_model_calls",
            })
            for frame in frames:
                self.assertEqual(frame.attack_number.tolist(), list(range(1, 13)))
                self.assertEqual(frame.cumulative_attack_model_calls.iloc[-1], 120)
                self.assertEqual(frame.cumulative_success_check_calls.iloc[-1], 60)
                self.assertEqual(frame.cumulative_asr.iloc[-1], 0)
                self.assertTrue(frame.cumulative_mean_attribute_changes_success.isna().all())
                self.assertTrue((frame.baseline_prediction == 0).all())

    def test_cumulative_metrics_use_latest_candidate_and_fixed_population(self):
        model = nn.Linear(1, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(-1)
        record, _ = run_trial(model, torch.zeros(1), 0,
                              {"sample": lambda: torch.ones(1)}, {"n": 0}, {}, .1)
        frame = summarize(pd.DataFrame([
            {**record, "input_id": 0, "round": 1, "success": True, "attribute_changes": 2},
            {**record, "input_id": 1, "round": 1, "success": False, "attribute_changes": 4},
            {**record, "input_id": 1, "round": 2, "success": True, "attribute_changes": 0},
        ]))
        self.assertEqual(frame.cumulative_asr.iloc[-1], 1)
        self.assertEqual(frame.cumulative_mean_attribute_changes_all.iloc[-1], 1)
        self.assertEqual(frame.cumulative_mean_attribute_changes_success.iloc[-1], 1)

    def test_warm_start_preserves_original_constraints_and_does_not_sample(self):
        original = torch.tensor([0., 1., 0.])
        start = torch.tensor([.4, 0., 1.])
        seen = []
        with patch("ipgd.cafa_attack.tabpgd.random_init_under_structure_constraint") as sample, patch(
            "ipgd.cafa_attack.tabpgd.compute_input_gradient",
            side_effect=lambda model, x, y: seen.append(x.clone()) or torch.tensor([1., 0., 1.]),
        ), patch("ipgd.cafa_attack.tabpgd.predict", return_value=0):
            measurement = AttackMeasurement()
            result = measured_sparse_tabpgd(
                measurement=measurement, x=original, y=0, model=None,
                epsilon=.5, alpha=.3, max_iter=2, max_sparse_iter=20,
                structure_constraints={}, numeric_attributes={"n": 0},
                onehot_groups={"c": [1, 2]}, initial_candidate=start,
            )
        self.assertIsNone(result)
        sample.assert_not_called()
        torch.testing.assert_close(seen[0], start)
        self.assertAlmostEqual(measurement.last_candidate[0].item(), .5)
        torch.testing.assert_close(original, torch.tensor([0., 1., 0.]))
        torch.testing.assert_close(start, torch.tensor([.4, 0., 1.]))

    def test_retry_skips_successes_passes_failed_candidate_and_stops_early(self):
        rows = pd.DataFrame({"n": [-1., 1.], "c": ["a", "a"]})
        preprocessor = build_preprocessor(["c"], ["n"])
        preprocessor.fit(rows)
        model = nn.Linear(2, 1)
        checkpoint = {"input_dim": 2, "numerical_columns": ["n"], "categorical_columns": ["c"]}
        calls = []

        def trial(model, x, baseline, constraints, numeric, groups, alpha, *, initial_candidate):
            calls.append((x.clone(), baseline, initial_candidate, alpha))
            success = len(calls) % 3 != 2
            candidate = torch.tensor([.25, 1.])
            from ipgd.cafa_attack.measurement import CALL_KEYS
            return {"success": success, "attribute_changes": 1,
                    "attack_seconds": .5,
                    **dict.fromkeys(CALL_KEYS, 0), "success_check_calls": 1,
                    "attack_model_calls": 2}, candidate

        with tempfile.TemporaryDirectory() as directory, patch(
            "experiments.run_sparse_sweep.load_saved_artifacts",
            return_value=(model, preprocessor, object(), checkpoint),
        ), patch("experiments.run_sparse_sweep.extract_dataset_split", return_value=(rows, None)), patch(
            "experiments.run_sparse_sweep.run_trial", side_effect=trial,
        ):
            output = run_experiment(parse_args([
                "--datasets", "adult", "--sample-size", "2", "--alphas", ".1", ".2",
                "--output-dir", directory,
            ]))
            summary = pd.read_csv(output / "adult/summary.csv")
            trials = pd.read_csv(output / "adult/trials.csv")
        self.assertEqual(trials.input_id.tolist(), [0, 1, 1] * 2)
        self.assertEqual(trials["round"].tolist(), [1, 1, 2] * 2)
        self.assertEqual(summary.asr.tolist(), [.5, 1.] * 2)
        self.assertEqual(summary.cumulative_attack_seconds.tolist(), [1., 1.5] * 2)
        self.assertEqual(summary.mean_cumulative_attack_model_calls.tolist(), [2., 3.] * 2)
        self.assertIsNone(calls[1][2])
        torch.testing.assert_close(calls[2][2], torch.tensor([.25, 1.]))
        torch.testing.assert_close(calls[1][0], calls[2][0])
        self.assertEqual(calls[1][1], calls[2][1])
        for first, second in zip(calls[:3], calls[3:]):
            torch.testing.assert_close(first[0], second[0])
            self.assertEqual(first[1], second[1])


if __name__ == "__main__":
    unittest.main()
