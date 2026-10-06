"""Fresh six-week GBDT task fit using only observed data and split oracles."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gbdt.synthetic.strategy_response import ARCHITECTURES

DATA = ROOT / "comparisons/mh_sensitive_six_week/dataset"
OUT = HERE / "six_week_models/native_gbdt"
MODEL_SCRIPT = HERE / "run_six_week_models.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=ARCHITECTURES,
                        default="factorized_nonlinear",
                        help="core candidate-response architecture; default matches the six-week fit")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("six_week_model_helpers", MODEL_SCRIPT)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    output_dir = (OUT if args.architecture == "factorized_nonlinear" else
                  HERE / "six_week_models/architecture_sweeps" / args.architecture / "native_gbdt")
    torch.set_num_threads(2)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (101, 202, 303):
        manifest = json.loads((DATA / f"seed_{seed}/manifest.json").read_text())
        with np.load(DATA / f"seed_{seed}/observed.npz", allow_pickle=False) as d:
            patient_ids = d["patient_ids"].copy()
            actions = d["assigned_arm"].astype(int)
            baseline_np = np.column_stack((d["baseline_gi"], d["baseline_hads_d"] / 21))
            outcomes_np = d["outcomes"].copy()
        split = {k: np.asarray(manifest["splits"][k], dtype=int)
                 for k in ("train", "validation", "test")}
        baseline = torch.tensor(baseline_np, dtype=torch.float32)
        action = torch.tensor(actions, dtype=torch.long)
        outcomes = torch.tensor(outcomes_np, dtype=torch.float32)
        torch.manual_seed(seed)
        model, fit = helpers.fit(helpers.StrategyGBDT(args.architecture), baseline, action, outcomes,
                                 split["train"], split["validation"], seed)
        predicted = helpers.candidate_predictions(model, baseline[split["test"]])
        scores = (.6 * predicted[..., 0] + .4 * predicted[..., 1]).mean(axis=2)
        choice = helpers.recommend_scores(scores, np.ones(scores.shape, dtype=bool), manifest["arms"])
        model_path = output_dir / f"seed_{seed}_gbdt.pt"
        torch.save(model.state_dict(), model_path)
        with np.load(DATA / f"seed_{seed}/test_oracle.npz", allow_pickle=False) as oracle:
            oracle_ids = oracle["patient_ids"].copy()
            utility = oracle["cumulative_utility"].copy()
        np.testing.assert_array_equal(patient_ids[split["test"]], oracle_ids)
        optimum = utility.argmin(axis=1)
        regret = utility[np.arange(len(choice)), choice] - utility.min(axis=1)
        rows.append({"seed": seed, "test_n": len(choice), "fit": fit,
                     "factual_mse": float(np.mean((predicted[np.arange(len(choice)), actions[split["test"]]] - outcomes_np[split["test"]]) ** 2)),
                     "top1_pct": float(100 * np.mean(choice == optimum)),
                     "tie_optimal_pct": float(100 * np.mean(regret <= 1e-10)),
                     "mean_regret": float(regret.mean()),
                     "choices": np.bincount(choice, minlength=3).tolist(),
                     "test_patient_ids": oracle_ids.tolist(), "scores": scores.tolist()})
    summary = {"benchmark": "six-week synthetic v1", "model": "GBDT six-week task-specific head",
               "estimator_kind": "PyTorch factorized response MLP; not gradient-boosted trees",
               "architecture": args.architecture,
               "architecture_source": "src/gbdt/synthetic/strategy_response.py",
               "input_fields": ["baseline_gi", "baseline_hads_d", "assigned_arm", "weekly outcomes"],
               "fit_data": "observed training rows; validation for early stopping; no oracle during fitting",
               "same_recommender": "recommend_scores", "seeds": rows,
               "pooled": {"test_n": sum(r["test_n"] for r in rows),
                          "top1_pct": float(np.mean([r["top1_pct"] for r in rows])),
                          "mean_regret": float(np.mean([r["mean_regret"] for r in rows]))}}
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["pooled"], indent=2))


if __name__ == "__main__":
    main()
