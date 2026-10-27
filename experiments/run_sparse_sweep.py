"""Sparse TabPGD evaluation: python3 -m experiments.run_sparse_sweep."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ipgd.cafa_attack.measurement import AttackMeasurement, CALL_KEYS, measured_sparse_tabpgd
from ipgd.cafa_attack.tabpgd import random_init_under_structure_constraint
from ipgd.data import extract_dataset_split
from ipgd.models import load_saved_artifacts
from ipgd.synthetic import build_structure_constraints
from ipgd.preprocessing import build_feature_layout
from ipgd.ipgd_attack.gradient import binary_from_probabilities, predict_probabilities
from ipgd.paths import DEFAULT_OUTPUT_DIR, RESULTS_DIR
from ipgd.io import create_unique_results_dir
from ipgd.metrics import attribute_changes


DATASETS = ("adult", "bank", "german")




def summarize(frame):
    """Attach fixed-population metrics at each completed round (one alpha)."""
    result = frame.copy()
    result["attack_number"] = np.arange(1, len(result) + 1)
    population = result.loc[result["round"] == 1, "input_id"].nunique()
    for round_number in result["round"].unique():
        history = result.loc[result["round"] <= round_number]
        latest = history.drop_duplicates("input_id", keep="last")
        mask = result["round"] == round_number
        result.loc[mask, "cumulative_asr"] = latest["success"].sum() / population
        result.loc[mask, "cumulative_mean_attribute_changes_all"] = latest["attribute_changes"].mean()
        result.loc[mask, "cumulative_mean_attribute_changes_success"] = latest.loc[
            latest["success"], "attribute_changes"
        ].mean()
        for key in ("success_check_calls", "attack_model_calls"):
            result.loc[mask, f"cumulative_{key}"] = int(history[key].sum())
        result.loc[mask, "mean_cumulative_attack_model_calls"] = history["attack_model_calls"].sum() / population
    return result


def run_trial(model, x, baseline, constraints, numeric_attributes, onehot_groups, alpha,
              *, initial_candidate=None):
    measurement = AttackMeasurement()
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    started = perf_counter()
    returned = measured_sparse_tabpgd(
        x=x.detach().clone(), y=baseline, model=model, epsilon=3.0, alpha=alpha,
        max_iter=100, max_sparse_iter=30, structure_constraints=constraints,
        numeric_attributes=numeric_attributes, onehot_groups=onehot_groups,
        measurement=measurement, initial_candidate=initial_candidate,
    )
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    attack_seconds = perf_counter() - started
    # A failed sparsification can leave a worse candidate in telemetry. Always
    # prefer the actual return value (the last successful candidate) in that case.
    candidate = returned if returned is not None else measurement.last_candidate
    if candidate is None:
        raise RuntimeError("Attack did not expose a candidate.")
    calls = measurement.calls
    success_checks = calls["initial_success_check_calls"] + calls["sparse_success_check_calls"]
    gradients = sum(calls[key] for key in CALL_KEYS if "gradient" in key)
    record = {
        "attack_seconds": attack_seconds,
        "success": returned is not None,
        "attribute_changes": attribute_changes(x, candidate, numeric_attributes, onehot_groups),
        **calls, "success_check_calls": success_checks,
        "attack_model_calls": success_checks + gradients,
    }
    return record, candidate.detach().cpu()


def run_experiment(args):
    output = create_unique_results_dir(args.output_dir)
    for dataset in args.datasets:
        dataset_id = DATASETS.index(dataset)
        device = torch.device(args.device)
        model, preprocessor, encoder, checkpoint = load_saved_artifacts(dataset, args.models_dir, device)
        numeric, groups = build_feature_layout(preprocessor, checkpoint)
        numeric_attributes = dict(zip(checkpoint["numerical_columns"], numeric))
        onehot_groups = {g.name: list(range(g.start, g.stop)) for g in groups}
        training_rows, _ = extract_dataset_split(dataset, encoder, split="train")
        seed_rng = np.random.default_rng(np.random.SeedSequence([args.random_state, dataset_id, 0]))
        seed_constraints = build_structure_constraints(training_rows, preprocessor, checkpoint, seed_rng)
        reference = torch.zeros(checkpoint["input_dim"], dtype=torch.float32, device=device)
        inputs = torch.stack([
            random_init_under_structure_constraint(reference, 3.0, seed_constraints)
            for _ in range(args.sample_size)
        ])
        baselines = binary_from_probabilities(predict_probabilities(model, inputs), 0.5).cpu().tolist()
        dataset_dir = output / dataset
        dataset_dir.mkdir()
        rng = np.random.default_rng()
        constraints = build_structure_constraints(training_rows, preprocessor, checkpoint, rng)
        summary_rows, trial_frames = [], []
        for alpha in args.alphas:
            records = []
            candidates = [None] * len(inputs)
            successful = [False] * len(inputs)
            for round_number in range(1, 4):
                for input_id, x in enumerate(inputs):
                    if successful[input_id]:
                        continue
                    seed_parts = [args.random_state, dataset_id, 1, input_id]
                    if round_number > 1:
                        seed_parts.append(round_number)
                    seed = np.random.SeedSequence(seed_parts)
                    rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
                    record, candidate = run_trial(
                        model, x, baselines[input_id], constraints,
                        numeric_attributes, onehot_groups, alpha,
                        initial_candidate=candidates[input_id],
                    )
                    candidates[input_id] = candidate
                    successful[input_id] = record["success"]
                    records.append({"alpha": alpha, "input_id": input_id,
                                    "round": round_number,
                                    "baseline_prediction": baselines[input_id], **record})
                frame = summarize(pd.DataFrame(records))
                last = frame.iloc[-1]
                summary_rows.append({
                    "alpha": alpha, "round": round_number, "evaluated_rows": len(inputs),
                    "successes": sum(successful), "asr": last["cumulative_asr"],
                    "mean_attribute_changes_all": last["cumulative_mean_attribute_changes_all"],
                    "mean_attribute_changes_success": last["cumulative_mean_attribute_changes_success"],
                    "mean_cumulative_attack_model_calls": last["mean_cumulative_attack_model_calls"],
                    "cumulative_attack_seconds": frame["attack_seconds"].sum(),
                    **{key: int(frame[key].sum()) for key in (
                        *CALL_KEYS, "success_check_calls", "attack_model_calls"
                    )},
                })
                # Persist completed rounds, including those of earlier alphas.
                pd.DataFrame(summary_rows).to_csv(dataset_dir / "summary.csv", index=False)
                pd.concat([*trial_frames, frame], ignore_index=True).to_csv(
                    dataset_dir / "trials.csv", index=False
                )
                print(f"{dataset} alpha={alpha:g} round={round_number}: "
                      f"{sum(successful)}/{len(inputs)} successful", flush=True)
                if all(successful):
                    break
            trial_frames.append(frame)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.03, 0.06, 0.12, 0.18, 0.30])
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "sparse_sweep")
    args = parser.parse_args(argv)
    if args.sample_size <= 0 or args.random_state < 0:
        parser.error("sample-size must be positive; random-state must be nonnegative.")
    if any(not np.isfinite(alpha) or alpha < 0 for alpha in args.alphas):
        parser.error("alphas must be finite and nonnegative.")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.alphas)) != len(args.alphas):
        parser.error("datasets and alphas must not contain duplicates.")
    return args


if __name__ == "__main__":
    print(f"Saved results to: {run_experiment(parse_args())}")
