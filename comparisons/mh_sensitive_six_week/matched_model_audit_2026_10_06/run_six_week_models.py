"""Factual-only six-week adaptations with one shared recommendation rule.

The benchmark is synthetic. Oracle arrays are opened only after all models and
validation-selected checkpoints have been frozen for a seed.
"""
import ast
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchdiffeq import odeint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.parent
DATA = BASE / "dataset"
OUT = HERE / "six_week_models"
FAIR = ROOT / "comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure"
sys.path.insert(0, str(FAIR))
sys.path.insert(0, str(ROOT / "src"))
from shared_recommender import recommend_scores
from gbdt.synthetic.strategy_response import build_strategy_response_model

SEEDS = (101, 202, 303)
MODELS = ("gbdt", "doflow", "foodkg")
DAY_INDICES = np.array((6, 13, 20, 27, 34, 41))
GI_WEIGHT, MH_WEIGHT = .6, .4
SOURCE_SHA256 = "eecf3ae683f266af99098f50672b8d3fcf75e89edd67926e87d0c53dddb95bdb"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream_classes():
    path = ROOT / "comparisons/doflow/.cache/upstream/main_simulation.py"
    if digest(path) != SOURCE_SHA256:
        raise ValueError("Pinned DoFlow upstream source checksum mismatch")
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name in ("RNN", "CNF")]
    if len(selected) != 2:
        raise ValueError("Released DoFlow RNN/CNF classes unavailable")
    namespace = {"torch": torch, "nn": nn, "F": F, "math": math,
                 "Optional": Optional, "odeint": odeint}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["RNN"], namespace["CNF"]


def one_hot(arms):
    return F.one_hot(arms.long(), 3).float()


def StrategyGBDT(architecture="factorized_nonlinear"):
    """Compatibility factory for the source package's strategy architecture."""
    return build_strategy_response_model(architecture)


class StrategyDoFlow(nn.Module):
    """Released RNN/CNF classes, adapted to weekly strategy and two outcomes."""
    def __init__(self, classes):
        super().__init__()
        RNN, CNF = classes
        self.rnns = nn.ModuleList([RNN(4, hidden_size=8, num_layers=1) for _ in range(2)])
        # Baseline(2), arm(3), week(1), previous outcomes(2), two RNNs(16).
        self.flows = nn.ModuleList([CNF(1, 24 + j, 32, 2) for j in range(2)])

    def step(self, baseline, arms, week, previous, hidden):
        arm = one_hot(arms)
        time = torch.full((len(arms), 1), float(week), dtype=baseline.dtype)
        rnn_out = []
        next_hidden = []
        for j, rnn in enumerate(self.rnns):
            inp = torch.cat((previous[:, j:j+1], arm, time), dim=-1)[:, None, :]
            out, _, state = rnn(inp, hidden[j])
            rnn_out.append(out[:, 0])
            next_hidden.append(state)
        cond = torch.cat((baseline, arm, time, previous, *rnn_out), dim=-1)
        latent = torch.zeros((len(arms), 1), dtype=baseline.dtype)
        gi_raw, _ = self.flows[0].sample(cond, num_steps=4, z0=latent)
        gi = torch.sigmoid(gi_raw)
        mh_raw, _ = self.flows[1].sample(torch.cat((cond, gi), dim=-1),
                                        num_steps=4, z0=latent)
        mh = torch.sigmoid(mh_raw)
        return torch.cat((gi, mh), dim=-1), next_hidden

    def forward(self, baseline, arms, weeks, factual=None):
        previous = baseline
        hidden = [None, None]
        predictions = []
        for index, week in enumerate(weeks):
            predicted, hidden = self.step(baseline, arms, week, previous, hidden)
            predictions.append(predicted)
            previous = factual[:, index] if factual is not None else predicted
        return torch.stack(predictions, dim=1)


def fit(model, baseline, arms, outcomes, train, validation, seed, flow=False):
    torch.manual_seed(seed)
    model = model.to("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=.008 if flow else .02)
    weeks = torch.arange(1, 7, dtype=torch.float32) / 6
    best, best_epoch, patience = math.inf, 0, 0
    best_state = None
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        fitted = model(baseline[train], arms[train], weeks,
                       outcomes[train] if flow else None) if flow else model(baseline[train], arms[train], weeks)
        loss = F.mse_loss(fitted, outcomes[train])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            # Select the checkpoint under the exact open-loop prediction mode
            # used to recommend an untried six-week strategy.
            predicted = model(baseline[validation], arms[validation], weeks)
            validation_mse = F.mse_loss(predicted, outcomes[validation]).item()
        if validation_mse < best - 1e-7:
            best, best_epoch, best_state, patience = validation_mse, epoch + 1, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
        if patience >= 30:
            break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "validation_open_loop_mse": best}


def candidate_predictions(model, baseline):
    n = len(baseline)
    all_b = baseline.repeat_interleave(3, dim=0)
    all_a = torch.arange(3).repeat(n)
    weeks = torch.arange(1, 7, dtype=torch.float32) / 6
    model.eval()
    with torch.no_grad():
        if isinstance(model, StrategyDoFlow):
            predictions = model(all_b, all_a, weeks)
        else:
            predictions = model(all_b, all_a, weeks)
    return predictions.numpy().reshape(n, 3, 6, 2)


def metrics(choice, utility):
    oracle = np.argmin(utility, axis=1)
    regret = utility[np.arange(len(choice)), choice] - utility.min(axis=1)
    return {"top1_pct": float(100 * np.mean(choice == oracle)),
            "optimal_with_ties_pct": float(100 * np.mean(regret <= 1e-10)),
            "mean_regret": float(regret.mean()),
            "choices": np.bincount(choice, minlength=3).tolist()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    pooled = {model: {"choices": [], "oracle": [], "weekly_oracle": [],
                      "final_oracle": [], "factual_error": []} for model in MODELS}
    oracle_choices = {"joint": [], "gi_only": [], "mh_only": []}
    hashes = {}
    for seed in SEEDS:
        manifest_path = DATA / f"seed_{seed}/manifest.json"
        observed_path = DATA / f"seed_{seed}/observed.npz"
        hashes[str(manifest_path.relative_to(ROOT))] = digest(manifest_path)
        hashes[str(observed_path.relative_to(ROOT))] = digest(observed_path)
        manifest = json.loads(manifest_path.read_text())
        with np.load(observed_path, allow_pickle=False) as obs:
            patient_ids = obs["patient_ids"].copy()
            arm = obs["assigned_arm"].copy()
            target = obs["outcomes"].copy()
            baseline = np.column_stack((obs["baseline_gi"], obs["baseline_hads_d"] / 21))
            np.testing.assert_array_equal(obs["week"], np.arange(1, 7))
        assert len(patient_ids) == len(set(patient_ids)) == 100
        assert target.shape == (100, 6, 2) and np.isfinite(target).all()
        assert baseline.shape == (100, 2) and np.isfinite(baseline).all()
        assert np.all((arm >= 0) & (arm < 3))
        train, validation, test = (np.array(manifest["splits"][name], dtype=int)
                                   for name in ("train", "validation", "test"))
        assert set(train).isdisjoint(validation) and set(train).isdisjoint(test)
        assert set(validation).isdisjoint(test) and len(train) + len(validation) + len(test) == 100
        b = torch.tensor(baseline, dtype=torch.float32)
        a = torch.tensor(arm, dtype=torch.long)
        y = torch.tensor(target, dtype=torch.float32)
        torch.manual_seed(seed)
        gbdt, gfit = fit(StrategyGBDT(), b, a, y, train, validation, seed)
        gpred = candidate_predictions(gbdt, b[test])
        torch.manual_seed(seed)
        doflow, dfit = fit(StrategyDoFlow(upstream_classes()), b, a, y,
                           train, validation, seed, flow=True)
        dpred = candidate_predictions(doflow, b[test])
        # Graph-only arm→outcome edges estimate change from each patient's
        # observed baseline, avoiding chance baseline imbalance across arms.
        # No oracle, literature effect coefficient, or test outcome enters them.
        factual_changes = target - baseline[:, None, :]
        arm_means = np.stack([factual_changes[train][arm[train] == candidate].mean(axis=(0, 1))
                             for candidate in range(3)])
        arm_counts = np.bincount(arm[train], minlength=3)
        assert (arm_counts > 0).all()
        kg_scores = arm_means @ np.array((GI_WEIGHT, MH_WEIGHT))
        scores = {
            "gbdt": (gpred[..., 0] * GI_WEIGHT + gpred[..., 1] * MH_WEIGHT).mean(axis=2),
            "doflow": (dpred[..., 0] * GI_WEIGHT + dpred[..., 1] * MH_WEIGHT).mean(axis=2),
            "foodkg": np.broadcast_to(kg_scores, (len(test), 3)),
        }
        # The same uncalibrated eligible-set/lexical selector is used verbatim.
        # There is no role-based calibration table for three strategy arms.
        eligible = np.ones((len(test), 3), dtype=bool)
        choices = {model: recommend_scores(scores[model], eligible, manifest["arms"])
                   for model in MODELS}
        frozen_path = OUT / f"seed_{seed}_frozen_models.pt"
        torch.save({"gbdt": gbdt.state_dict(), "doflow": doflow.state_dict(),
                    "foodkg_arm_outcome_edges": arm_means, "train_arm_counts": arm_counts}, frozen_path)
        # Test oracle is read only after all three models and choices freeze.
        oracle_path = DATA / f"seed_{seed}/test_oracle.npz"
        hashes[str(oracle_path.relative_to(ROOT))] = digest(oracle_path)
        with np.load(oracle_path, allow_pickle=False) as oracle:
            np.testing.assert_array_equal(patient_ids[test], oracle["patient_ids"])
            cumulative = oracle["cumulative_utility"].copy()
            final = oracle["final_week_utility"].copy()
            gi_only = np.argmin(oracle["gi"].mean(axis=2), axis=1)
            mh_only = np.argmin(oracle["mh"].mean(axis=2), axis=1)
            weekly = (GI_WEIGHT * oracle["gi"][:, :, DAY_INDICES] +
                      MH_WEIGHT * oracle["mh"][:, :, DAY_INDICES]).mean(axis=2)
        oracle_choices["joint"].extend(np.argmin(cumulative, axis=1).tolist())
        oracle_choices["gi_only"].extend(gi_only.tolist())
        oracle_choices["mh_only"].extend(mh_only.tolist())
        for model in MODELS:
            choice = choices[model]
            factual_mse = None
            if model in ("gbdt", "doflow"):
                pred = gpred if model == "gbdt" else dpred
                factual = pred[np.arange(len(test)), arm[test]]
                factual_mse = float(np.mean((factual - target[test]) ** 2))
                pooled[model]["factual_error"].extend(np.mean((factual - target[test]) ** 2, axis=(1, 2)).tolist())
            row = {"seed": seed, "model": model,
                   "cumulative_42d": metrics(choice, cumulative),
                   "observed_week_grid": metrics(choice, weekly),
                   "final_week": metrics(choice, final),
                   "factual_mse": factual_mse,
                   "training": gfit if model == "gbdt" else dfit if model == "doflow" else
                   {"train_arm_counts": arm_counts.tolist(), "arm_outcome_edges": arm_means.tolist()}}
            all_rows.append(row)
            pooled[model]["choices"].extend(choice.tolist())
            pooled[model]["oracle"].extend(cumulative.tolist())
            pooled[model]["weekly_oracle"].extend(weekly.tolist())
            pooled[model]["final_oracle"].extend(final.tolist())
        np.savez_compressed(OUT / f"seed_{seed}_recommendations.npz",
                            patient_ids=patient_ids[test], gbdt=choices["gbdt"],
                            doflow=choices["doflow"], foodkg=choices["foodkg"],
                            gbdt_scores=scores["gbdt"], doflow_scores=scores["doflow"],
                            foodkg_scores=scores["foodkg"])
    summary = {}
    joint_choice = np.asarray(oracle_choices["joint"])
    gi_choice = np.asarray(oracle_choices["gi_only"])
    changed = joint_choice != gi_choice
    for model, values in pooled.items():
        choice = np.asarray(values["choices"])
        summary[model] = {
            "cumulative_42d": metrics(choice, np.asarray(values["oracle"])),
            "observed_week_grid": metrics(choice, np.asarray(values["weekly_oracle"])),
            "final_week": metrics(choice, np.asarray(values["final_oracle"])),
            "factual_mse": float(np.mean(values["factual_error"])) if values["factual_error"] else None,
            "accuracy_when_joint_differs_from_gi_pct":
                float(100 * np.mean(choice[changed] == joint_choice[changed])) if changed.any() else None,
            "accuracy_when_joint_equals_gi_pct":
                float(100 * np.mean(choice[~changed] == joint_choice[~changed])) if (~changed).any() else None,
        }
    oracle_summary = {key: np.bincount(np.asarray(values), minlength=3).tolist()
                      for key, values in oracle_choices.items()}
    oracle_summary["mh_changes_from_gi_only_count"] = int(changed.sum())
    oracle_summary["low_fodmap_for_all_top1_pct"] = float(100 * np.mean(joint_choice == 1))
    result = {"benchmark": "synthetic six-week v1",
              "comparison_status": "withdrawn: DoFlow and FoodKG architectures were modified beyond the recommender",
              "valid_as_unchanged_architecture_comparison": False,
              "models": MODELS,
              "patients": 45, "decisions": 45, "seeds": SEEDS,
              "same_recommender_all_models": True,
              "recommender_source": str((FAIR / "shared_recommender.py").relative_to(ROOT)),
              "recommender_function": "recommend_scores",
              "fit_uses": "observed train rows; validation rows for GBDT/DoFlow early stopping",
              "oracle_use": "test evaluation only; read after choices and model files freeze",
              "fixed_utility": {"gi": GI_WEIGHT, "mh": MH_WEIGHT},
              "prediction_grid": "six observed week endpoints (days 7,14,21,28,35,42)",
              "primary_oracle_grid": "daily cumulative days 1-42",
              "foodkg_status": "new empirical arm-outcome graph-score adapter, not original nutrient graph",
              "pooled": summary, "oracle_choice_diagnostics": oracle_summary,
              "by_seed": all_rows, "source_sha256": hashes,
              "upstream_doflow_sha256": SOURCE_SHA256}
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(summary)
    print(json.dumps(summary, indent=2))


def plot(summary):
    colors = ("#3273b9", "#dc8d2f", "#48a083")
    names = ("GBDT", "DoFlow", "FoodKG\narm graph")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, key, title, unit in ((axes[0], "top1_pct", "Exact Top-1", "%"),
                                 (axes[1], "mean_regret", "Mean regret", "")):
        values = [summary[model]["cumulative_42d"][key] for model in MODELS]
        bars = ax.bar(names, values, color=colors)
        ax.bar_label(bars, labels=[f"{v:.1f}{unit}" if unit else f"{v:.4f}"
                                   for v in values], padding=3)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(y=.18)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Percent of 45 simulated patients")
    axes[1].set_ylabel("Excess 42-day mean utility")
    fig.suptitle("ARCHIVED: modified DoFlow/FoodKG task adapters")
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"recommendation_results.{ext}", dpi=180, facecolor="white")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    x = np.arange(3)
    width = .25
    for offset, (key, label) in zip((-.25, 0, .25),
                                    (("cumulative_42d", "42-day cumulative"),
                                     ("observed_week_grid", "Observed week grid"),
                                     ("final_week", "Final week"))):
        values = [summary[model][key]["top1_pct"] for model in MODELS]
        ax.bar(x + offset, values, width, label=label)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Exact Top-1 accuracy (%)")
    ax.set_title("ARCHIVED task adapters: horizon sensitivity")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"horizon_sensitivity.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
