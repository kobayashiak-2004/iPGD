"""Synthetic-input num-only experiment evaluated until 1000 successes per condition."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

import ipgd.synthetic as base
from ipgd.metrics import _attribute_l0
from ipgd.io import create_unique_results_dir
from ipgd.ipgd_attack.num_only import run_method_attack
from ipgd.paths import RESULTS_DIR as GENERATED_RESULTS_DIR


ALPHAS = (0.03, 0.06, 0.12, 0.18, 0.30)
ROUND_LIMITS = (50, 100)
RESULTS_DIR = GENERATED_RESULTS_DIR / "num_only_rounds"


class StateHistory:
    """Exact feature-value equality, local to one sample and condition."""

    def __init__(self, initial):
        self.seen = {self.key(initial)}

    @staticmethod
    def key(state):
        # Float values preserve exact equality, including +0 == -0; no rounding.
        return tuple(state.detach().cpu().reshape(-1).tolist())

    def __call__(self, row_index, state):
        key = self.key(state)
        if key in self.seen:
            return True
        self.seen.add(key)
        return False


def evaluate_condition(model, inputs, baselines, numeric, groups, alpha, max_rounds,
                       method="num-only"):
    """Keep all search state independent; one call per active sample per round."""
    if inputs.device.type == "cuda":
        torch.cuda.synchronize(inputs.device)
    started = perf_counter()
    candidates = inputs.detach().clone()
    histories = [StateHistory(row) for row in inputs]
    successful = torch.zeros(len(inputs), dtype=torch.bool, device=inputs.device)
    failed = torch.zeros_like(successful)
    trials = torch.zeros(len(inputs), dtype=torch.int64, device=inputs.device)
    termination = "max_rounds"
    model_calls = [0] * len(inputs)

    def count_model_call(event):
        # The attack emits events only for step gradients and success checks.
        model_calls[input_id] += 1

    for round_number in range(1, max_rounds + 1):
        for input_id in torch.where(~successful & ~failed)[0].tolist():
            result = run_method_attack(
                model=model, original_tensor=candidates[input_id:input_id + 1],
                initial_binary=baselines[input_id:input_id + 1], threshold=0.5,
                numerical_indices=numeric, onehot_groups=groups, steps=1,
                numeric_step=alpha, numeric_clip=3.0, method=method,
                epsilon=3.0, reference_tensor=inputs[input_id:input_id + 1],
                stop_on_state=histories[input_id],
                model_call_observer=count_model_call,
            )
            trials[input_id] += 1
            candidates[input_id] = result["attacked_tensor"][0]
            successful[input_id] = result["successful"][0]
            failed[input_id] = result["termination_reason"][0] == "stalled"
        if bool(successful.all()):
            termination = "success"
            break
        if bool((successful | failed).all()):
            termination = "all_finished"
            break
    if inputs.device.type == "cuda":
        torch.cuda.synchronize(inputs.device)
    elapsed = perf_counter() - started
    changes = _attribute_l0(inputs, candidates, numeric, groups).float()
    successes = int(successful.sum().item())
    success_flags = successful.cpu().tolist()
    condition = {"method": method, "alpha": alpha, "max_rounds": max_rounds}
    summary = dict(
        condition, evaluated_rows=len(inputs), rounds_executed=round_number,
        termination_reason=termination, final_asr=successes / len(inputs),
        stopped_or_cycling_samples=int(failed.sum().item()),
        mean_attribute_l0_all=changes.mean().item(),
        mean_attribute_l0_success=changes[successful].mean().item() if successes else None,
        total_trials=int(trials.sum().item()), elapsed_seconds=elapsed,
        total_model_calls=sum(model_calls),
        mean_model_calls_all=sum(model_calls) / len(inputs),
        mean_model_calls_success=(sum(count for count, success in zip(model_calls, success_flags)
                                      if success) / successes if successes else None),
    )
    samples = pd.DataFrame({
        **condition, "input_id": range(len(inputs)),
        "success": successful.cpu().tolist(),
        "attribute_l0": changes.long().cpu().tolist(),
        "trial_count": trials.cpu().tolist(),
        "model_call_count": model_calls,
    })
    return samples, summary, candidates


def run_experiment(args):
    output = create_unique_results_dir(args.output_dir)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update(method="num-only", alphas=ALPHAS, max_rounds=ROUND_LIMITS,
                  model_call_scope="step gradient inference and post-update success checks only; excludes baseline prediction, initial/final loss reporting, and backward",
                  numeric_range=[-3, 3], threshold=0.5, asr_plateau_enabled=False,
                  epsilon=3.0, cost_reference="original input before all rounds",
                  cost_scope="numeric attributes only", clip_order=["range", "cost"],
                  duplicate_comparison="exact full-feature equality after every internal update")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.manual_seed(args.random_state)
    device = torch.device(args.device)
    for dataset in args.datasets:
        model, preprocessor, encoder, checkpoint = base.load_saved_artifacts(
            dataset, args.models_dir, device)
        model.eval()
        numeric, groups = base.build_feature_layout(preprocessor, checkpoint)
        training_rows, _ = base.extract_dataset_split(dataset, encoder, split="train")
        rng = np.random.default_rng(np.random.SeedSequence(
            [args.random_state, base.DATASETS.index(dataset), 0]))
        constraints = base.build_structure_constraints(training_rows, preprocessor, checkpoint, rng)
        reference = torch.zeros(checkpoint["input_dim"], dtype=torch.float32, device=device)
        # Reuse a common input prefix across conditions, extending it on demand.
        input_pool, baseline_pool = [], []
        dataset_dir = output / dataset
        dataset_dir.mkdir()
        summaries, sample_frames = [], []
        for alpha in ALPHAS:
            for max_rounds in ROUND_LIMITS:
                batches, state_batches, batch_summaries = [], [], []
                successes, evaluated = 0, 0
                while successes < args.target_successes:
                    # Even if every input succeeds, this batch cannot overshoot.
                    batch_size = args.target_successes - successes
                    required = evaluated + batch_size
                    if required > len(input_pool):
                        new_inputs = torch.stack([
                            base.random_init_under_structure_constraint(reference, 3.0, constraints)
                            for _ in range(required - len(input_pool))
                        ])
                        new_baselines = base.binary_from_probabilities(
                            base.predict_probabilities(model, new_inputs), 0.5)
                        input_pool.extend(new_inputs.detach().cpu().unbind())
                        baseline_pool.extend(new_baselines.detach().cpu().unbind())
                        torch.save({
                            "inputs": torch.stack(input_pool),
                            "baseline_predictions": torch.stack(baseline_pool),
                            "numeric_indices": numeric,
                            "onehot_groups": [
                                {"name": g.name, "start": g.start, "stop": g.stop}
                                for g in groups],
                        }, dataset_dir / "inputs.pt")
                    inputs = torch.stack(input_pool[evaluated:required]).to(device)
                    baselines = torch.stack(baseline_pool[evaluated:required]).to(device)
                    batch, batch_summary, batch_states = evaluate_condition(
                        model, inputs, baselines, numeric, groups, alpha, max_rounds)
                    batch["input_id"] += evaluated
                    batches.append(batch)
                    state_batches.append(batch_states.cpu())
                    batch_summaries.append(batch_summary)
                    successes += int(batch["success"].sum())
                    evaluated += len(batch)
                samples = pd.concat(batches, ignore_index=True)
                states = torch.cat(state_batches)
                summary = dict(
                    method="num-only", alpha=alpha, max_rounds=max_rounds,
                    evaluated_rows=evaluated,
                    rounds_executed=max(s["rounds_executed"] for s in batch_summaries),
                    termination_reason="target_successes", successful_rows=successes,
                    final_asr=successes / evaluated,
                    stopped_or_cycling_samples=sum(
                        s["stopped_or_cycling_samples"] for s in batch_summaries),
                    mean_attribute_l0_all=samples["attribute_l0"].mean(),
                    mean_attribute_l0_success=samples.loc[
                        samples["success"], "attribute_l0"].mean(),
                    total_trials=int(samples["trial_count"].sum()),
                    total_model_calls=int(samples["model_call_count"].sum()),
                    mean_model_calls_all=samples["model_call_count"].mean(),
                    mean_model_calls_success=samples.loc[
                        samples["success"], "model_call_count"].mean(),
                    elapsed_seconds=sum(s["elapsed_seconds"] for s in batch_summaries),
                )
                summaries.append(summary)
                sample_frames.append(samples)
                pd.DataFrame(summaries).to_csv(dataset_dir / "summary.csv", index=False)
                pd.concat(sample_frames, ignore_index=True).to_csv(dataset_dir / "samples.csv", index=False)
                torch.save(states.cpu(), dataset_dir / f"states_alpha_{alpha:g}_rounds_{max_rounds}.pt")
                print(f"{dataset} alpha={alpha:g} max_rounds={max_rounds}: "
                      f"ASR={summary['final_asr']:.4f}", flush=True)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--models-dir", type=Path, default=base.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    if args.random_state < 0:
        parser.error("random-state must be nonnegative.")
    args.datasets = list(base.DATASETS)
    args.target_successes = 1000
    args.attack_steps = 10
    return args


if __name__ == "__main__":
    print(f"Saved results to: {run_experiment(parse_args())}")
