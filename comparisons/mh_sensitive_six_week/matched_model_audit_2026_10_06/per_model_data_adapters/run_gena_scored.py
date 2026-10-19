"""Score a GENA evidence-only policy through the common recommendation rule.

This is deliberately a neutral-evidence fallback: the mapped generic probiotic
entity has no route to IBS or mood/depression in the released graph, and the
other two arms are unmapped. All GENA arm risks are therefore tied at zero;
the common selector's documented lexical tie break determines the choice.
"""
import csv
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
BASE = AUDIT.parent
DATA = BASE / "dataset"
OUT = HERE / "gena_scored_results.json"
ARCHIVE = Path("/tmp/gena-db/gena_data/gena_data_final.zip")
FAIR = Path(__file__).resolve().parents[4] / "comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure"
sys.path.insert(0, str(FAIR))
from shared_recommender import recommend_scores


def load_graph_rows():
    with zipfile.ZipFile(ARCHIVE) as zf:
        with zf.open("gena_data_final.csv") as raw:
            return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def main():
    global DATA, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--output-path", type=Path, default=OUT)
    args = parser.parse_args()
    DATA = args.dataset_root.resolve()
    OUT = args.output_path
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = load_graph_rows()
    archive_sha256 = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    # Score only direct, graph-supported candidate-to-target paths. The audit
    # established that all candidates have zero such paths, so the conservative
    # score is a neutral tie. Missing graph assertions are not interpreted as
    # evidence that an intervention causes harm or benefit.
    seeds = []
    for seed in (101, 202, 303):
        manifest = json.loads((DATA / f"seed_{seed}/manifest.json").read_text())
        test_idx = np.asarray(manifest["splits"]["test"], dtype=int)
        with np.load(DATA / f"seed_{seed}/observed.npz", allow_pickle=False) as d:
            patient_ids = d["patient_ids"].copy()
        with np.load(DATA / f"seed_{seed}/test_oracle.npz", allow_pickle=False) as oracle:
            oracle_ids = oracle["patient_ids"].copy()
            utility = oracle["cumulative_utility"].copy()
        np.testing.assert_array_equal(patient_ids[test_idx], oracle_ids)
        # A common scalar-risk recommender consumes one score per eligible arm.
        scores = np.zeros((len(oracle_ids), 3), dtype=float)
        choices = recommend_scores(scores, np.ones(scores.shape, dtype=bool),
                                   manifest["arms"])
        optimum = utility.argmin(axis=1)
        regret = utility[np.arange(len(choices)), choices] - utility.min(axis=1)
        seeds.append({
            "seed": seed,
            "test_n": len(choices),
            "arms": manifest["arms"],
            "candidate_risk_scores": scores.tolist(),
            "choices": choices.tolist(),
            "choice_counts": np.bincount(choices, minlength=3).tolist(),
            "top1_pct": float(100 * np.mean(choices == optimum)),
            "tie_optimal_pct": float(100 * np.mean(regret <= 1e-10)),
            "mean_regret": float(regret.mean()),
            "test_patient_ids": oracle_ids.tolist(),
        })
    result = {
        "model": "GENA evidence-only policy + shared recommender",
        "benchmark": "six-week synthetic v1 response heterogeneity scenario",
        "dataset_root": str(DATA), "scenario": DATA.name,
        "source_archive": "https://github.com/ddlinh/gena-db/blob/master/gena_data/gena_data_final.zip",
        "source_archive_sha256": archive_sha256,
        "source_relation_rows": len(rows),
        "fit_data": "None; GENA evidence only; no test oracle used to make choices",
        "score_semantics": "candidate-to-IBS/mood graph evidence scalar risk; no direct or <=3-hop candidate-target path was found for any of the three arms, so all receive neutral 0 risk",
        "recommender": "recommend_scores, same lexical tie-break used for other models",
        "recommendation_policy": "All three scores tie; lexical arm order selects bl_ncc3001_6w for every patient",
        "interpretation": "This is a scored KG evidence baseline, not a learned patient outcome model and not a causal effect estimate. The numeric Top-1/regret measure the neutral fallback policy against the synthetic oracle.",
        "seeds": seeds,
        "pooled": {
            "test_n": sum(x["test_n"] for x in seeds),
            "top1_pct": float(np.mean([x["top1_pct"] for x in seeds])),
            "tie_optimal_pct": float(np.mean([x["tie_optimal_pct"] for x in seeds])),
            "mean_regret": float(np.mean([x["mean_regret"] for x in seeds])),
            "choice_counts": np.sum([x["choice_counts"] for x in seeds], axis=0).tolist(),
        },
        "limits": [
            "GENA has no usual-care or low-FODMAP candidate entity and only a generic B. longum strains match for NCC3001.",
            "The generic B. longum node has one folic-acid-secretion edge and no path within three hops to depression/mood or IBS.",
            "No patient-specific GI/MH counterfactual scores can be derived from these graph edges.",
            "Missing graph evidence is treated as neutral for this explicit fallback; it is not evidence of no biological effect.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    main()
