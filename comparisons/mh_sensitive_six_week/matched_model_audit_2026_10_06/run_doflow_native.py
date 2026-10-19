"""Fit the repository's DoFlow implementation to the available six-week fields.

The released DoFlow RNN/CNF core and its existing 4-node Adapter architecture
are loaded unchanged. Dataset arms map to two treatment indicators; context is
constant because this dataset has no context field. Test oracle is read only
after fitting, validation selection, and recommendations are frozen.
"""
import ast
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchdiffeq import odeint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "comparisons/mh_sensitive_six_week/dataset"
OUT = HERE / "six_week_models/native_doflow"
DOFLOW = ROOT / "comparisons/doflow"
SOURCE = DOFLOW / ".cache/upstream/main_simulation.py"
SHA = "eecf3ae683f266af99098f50672b8d3fcf75e89edd67926e87d0c53dddb95bdb"
DOSES = np.asarray([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
ARMS = ("usual_care", "low_fodmap", "bifidobacterium_longum_ncc3001")
PARENTS = {2: [0, 1], 3: [0, 1, 2]}
K = 10
GI_WEIGHT, MH_WEIGHT = .6, .4


def classes_and_adapter():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Pinned DoFlow upstream source checksum mismatch")
    upstream = [n for n in ast.parse(SOURCE.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name in ("RNN", "CNF")]
    if len(upstream) != 2:
        raise ValueError("Pinned DoFlow RNN/CNF definitions are missing")
    ns = {"torch": torch, "nn": nn, "F": F, "math": math,
          "Optional": Optional, "odeint": odeint}
    exec(compile(ast.Module(body=upstream, type_ignores=[]), str(SOURCE), "exec"), ns)
    runner = DOFLOW / "run.py"
    adapter_node = next(n for n in ast.parse(runner.read_text()).body
                        if isinstance(n, ast.ClassDef) and n.name == "Adapter")
    ns.update({"np": np, "PARENTS": PARENTS, "K": K})
    exec(compile(ast.Module(body=[adapter_node], type_ignores=[]), str(runner), "exec"), ns)
    return (ns["RNN"], ns["CNF"]), ns["Adapter"]


def read_seed(seed):
    manifest = json.loads((DATA / f"seed_{seed}/manifest.json").read_text())
    with np.load(DATA / f"seed_{seed}/observed.npz", allow_pickle=False) as d:
        ids = d["patient_ids"].copy()
        action = d["assigned_arm"].astype(int)
        baseline = np.column_stack((d["baseline_gi"], d["baseline_hads_d"] / 21))
        y = d["outcomes"].copy()
    n = len(ids)
    raw = np.zeros((n, 7, 4), dtype=np.float32)
    raw[:, 0, 2:] = baseline
    raw[:, 1:, :2] = DOSES[action, None, :]
    raw[:, 1:, 2:] = y
    # Context was an explicit DoFlow input in the earlier benchmark. This
    # dataset has none, so the dimension remains constant and carries no signal.
    context = np.zeros((n, 7), dtype=np.float32)
    split = {k: np.asarray(manifest["splits"][k], dtype=int)
             for k in ("train", "validation", "test")}
    return ids, action, raw, context, split, manifest


def validation_mse(model, raw, context, ids, actions):
    errors = []
    model.eval()
    with torch.no_grad():
        for t in range(6):
            pred = model.predict(raw[:, :t+1], context[:, :t+1], DOSES,
                                 samples=32, steps=10)
            selected = pred[np.arange(len(raw)), actions]
            errors.extend(((selected - raw[:, t+1, 2:]) ** 2).reshape(-1).tolist())
    return float(np.mean(errors))


def train_one(classes, adapter_cls, raw_train, ctx_train, raw_val, ctx_val,
              val_actions, seed, hidden, max_epochs=300):
    torch.manual_seed(seed)
    model = adapter_cls(classes, hidden, raw_train, ctx_train).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    records, snapshots = [], {}
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in np.array_split(rng.permutation(len(raw_train)), 4):
            optimizer.zero_grad()
            loss = model.loss(raw_train[batch], ctx_train[batch])
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 1.)
            optimizer.step()
        if epoch in (50, 150, 300):
            score = validation_mse(model, raw_val, ctx_val, None, val_actions)
            records.append({"hidden": hidden, "epochs": epoch,
                            "validation_factual_mse": score})
            snapshots[epoch] = copy.deepcopy(model.state_dict())
    return model, records, snapshots


def rollouts(model, baseline):
    n = len(baseline)
    predictions = np.zeros((n, 3, 6, 2), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for arm in range(3):
            history = np.zeros((n, 1, 4), dtype=np.float32)
            history[:, 0, 2:] = baseline
            ctx = np.zeros((n, 1), dtype=np.float32)
            dose = DOSES[arm:arm+1]
            for week in range(6):
                step = model.predict(history, ctx, dose, samples=64, steps=12)[:, 0]
                predictions[:, arm, week] = step
                row = np.concatenate((np.broadcast_to(dose, (n, 2)), step), axis=1)
                history = np.concatenate((history, row[:, None]), axis=1)
                ctx = np.concatenate((ctx, np.zeros((n, 1), dtype=np.float32)), axis=1)
    return predictions


def choose(scores, arms):
    import sys
    sys.path.insert(0, str(ROOT / "comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure"))
    from shared_recommender import recommend_scores
    eligible = np.ones(scores.shape, dtype=bool)
    return recommend_scores(scores, eligible, list(arms))


def main():
    global DATA, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    DATA = args.dataset_root.resolve()
    OUT = args.output_dir or OUT
    torch.set_num_threads(2)
    classes, Adapter = classes_and_adapter()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (101, 202, 303):
        ids, actions, raw, context, split, manifest = read_seed(seed)
        train, valid, test = (split[x] for x in ("train", "validation", "test"))
        candidates = []
        for hidden in (15, 32):
            _, records, _ = train_one(classes, Adapter, raw[train], context[train],
                                      raw[valid], context[valid], actions[valid],
                                      seed + 420, hidden)
            candidates.extend(records)
        best = min(candidates, key=lambda x: (x["validation_factual_mse"], x["hidden"], x["epochs"]))
        torch.manual_seed(seed + 420)
        model = Adapter(classes, best["hidden"], raw[train], context[train]).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        rng = np.random.default_rng(seed + 420)
        for _ in range(best["epochs"]):
            model.train()
            for batch in np.array_split(rng.permutation(len(train)), 4):
                optimizer.zero_grad()
                loss = model.loss(raw[train][batch], context[train][batch])
                loss.backward()
                torch.nn.utils.clip_grad_value_(model.parameters(), 1.)
                optimizer.step()
        factual_mse = validation_mse(model, raw[valid], context[valid], None, actions[valid])
        pred = rollouts(model, raw[test, 0, 2:])
        scores = (GI_WEIGHT * pred[..., 0] + MH_WEIGHT * pred[..., 1]).mean(axis=2)
        choice = choose(scores, manifest["arms"])
        # Open the test oracle only after the fitted model and policy are frozen.
        with np.load(DATA / f"seed_{seed}/test_oracle.npz", allow_pickle=False) as oracle:
            oracle_u = oracle["cumulative_utility"].copy()
        opt = np.argmin(oracle_u, axis=1)
        regret = oracle_u[np.arange(len(test)), choice] - oracle_u.min(axis=1)
        rows.append({"seed": seed, "test_n": len(test), "hidden": best["hidden"],
                     "epochs": best["epochs"], "validation_factual_mse": factual_mse,
                     "top1_pct": float(100*np.mean(choice == opt)),
                     "tie_optimal_pct": float(100*np.mean(regret <= 1e-10)),
                     "mean_regret": float(regret.mean()),
                     "choices": np.bincount(choice, minlength=3).tolist(),
                     "patient_ids": ids[test].tolist(),
                     "scores": scores.tolist(), "source_sha256": SHA,
                     "mapping": {"usual_care": [0, 0], "low_fodmap": [1, 0],
                                 "bifidobacterium_longum_ncc3001": [0, 1]},
                     "missing_context_policy": "constant zero; field absent from dataset",
                     "oracle_use": "test evaluation after policy freeze"})
        torch.save({"state_dict": model.cpu().state_dict(), "selected": best},
                   OUT / f"seed_{seed}_doflow.pt")
        print(json.dumps(rows[-1] | {"scores": "stored"}, sort_keys=True), flush=True)
    summary = {"benchmark": "six-week synthetic v1 response heterogeneity scenario",
               "dataset_root": str(DATA), "scenario": DATA.name,
               "model": "DoFlow original RNN/CNF core and repository Adapter architecture",
               "status": "task-specific data interface; no new predictor layers",
               "seeds": rows,
               "pooled": {"test_n": sum(r["test_n"] for r in rows),
                          "top1_pct": float(np.mean([r["top1_pct"] for r in rows])),
                          "mean_regret": float(np.mean([r["mean_regret"] for r in rows]))},
               "foodkg": "not scoreable: no intervention menu/nutrient vectors or NCC3001 strain edge",
               "recommender": "same recommend_scores function as other six-week runs"}
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["pooled"], indent=2))


if __name__ == "__main__":
    main()
