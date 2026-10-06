"""Summarize each model only where the six-week dataset supplies inputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
ROOT = HERE.parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gbdt-architecture",
                        choices=("factorized_nonlinear", "linear_factorized"),
                        default="factorized_nonlinear",
                        help="which freshly trained GBDT adapter run to compare")
    args = parser.parse_args()
    gbdt_path = (AUDIT / "six_week_models/native_gbdt/results.json"
                 if args.gbdt_architecture == "factorized_nonlinear" else
                 AUDIT / "six_week_models/architecture_sweeps" /
                 args.gbdt_architecture / "native_gbdt/results.json")
    gbdt = json.loads(gbdt_path.read_text())
    doflow = json.loads((AUDIT / "six_week_models/native_doflow/results.json").read_text())
    gena_audit = json.loads((HERE / "gena_adapter_audit.json").read_text())
    gena_run = json.loads((HERE / "gena_scored_results.json").read_text())
    gena = {
        "status": "scored; GENA evidence-only neutral fallback through common recommender",
        "top1_pct": gena_run["pooled"]["top1_pct"],
        "mean_regret": gena_run["pooled"]["mean_regret"],
        "published_graph_relations": 43367,
        "published_evaluation": "manual evaluation of extracted relation quality; no patient-level recommendation benchmark",
        "six_week_benchmark_compatibility": "scored as an explicit neutral-evidence fallback; it has no patient-specific GI/MH utility estimates or candidate-to-target paths",
        "adapter_audit": "gena_adapter_audit.json",
        "scored_run": "gena_scored_results.json",
        "score_semantics": gena_run["score_semantics"],
        "recommendation_policy": gena_run["recommendation_policy"],
        "choice_counts": gena_run["pooled"]["choice_counts"],
        "candidate_arm_entity_match_counts": {k: v["label_count"] for k, v in gena_audit["candidate_arm_entity_matches"].items()},
        "generic_bifidobacterium_incident_edges": len(gena_audit["generic_bifidobacterium_incident_edges"]),
        "generic_bifidobacterium_paths_to_depression_mood_or_ibs_within_three_hops": 0,
        "shared_recommender_called": True,
        "sources": {
            "paper": "https://doi.org/10.1016/j.jbi.2023.104460",
            "repository": "https://github.com/ddlinh/gena-db",
        },
    }
    models = {
        "gbdt_six_week_adapter": {
            "status": "scored; task-specific GBDT fitted on six-week data",
            "top1_pct": gbdt["pooled"]["top1_pct"],
            "mean_regret": gbdt["pooled"]["mean_regret"],
            "training_mse": float(np.mean([r["factual_mse"] for r in gbdt["seeds"]])),
            "architecture": gbdt.get("architecture", "factorized_nonlinear"),
            "architecture_source": gbdt.get("architecture_source", "src/gbdt/synthetic/strategy_response.py"),
            "estimator_kind": gbdt.get("estimator_kind", "PyTorch factorized response MLP; not gradient-boosted trees"),
            "architecture_knob": "run_gbdt_native.py --architecture {factorized_nonlinear|linear_factorized}",
            "inputs": ["baseline GI", "baseline HADS-D", "assigned strategy", "weekly outcomes"],
            "source": "run_gbdt_native.py; fresh task-specific model head",
        },
        "doflow": {
            "status": "scored; released RNN/CNF and repository DoFlow Adapter architecture",
            "top1_pct": doflow["pooled"]["top1_pct"],
            "mean_regret": doflow["pooled"]["mean_regret"],
            "training_mse": None,
            "inputs": ["baseline GI", "baseline HADS-D", "assigned strategy indicators", "weekly outcomes"],
            "source": "run_doflow_native.py; original 4-node architecture, constant context because absent",
        },
        "gena": {
            "status": gena["status"],
            "top1_pct": gena["top1_pct"],
            "mean_regret": gena["mean_regret"],
            "training_mse": None,
            "published_graph_relations": gena["published_graph_relations"],
            "published_evaluation": gena["published_evaluation"],
            "six_week_benchmark_compatibility": gena["six_week_benchmark_compatibility"],
            "score_semantics": gena["score_semantics"],
            "recommendation_policy": gena["recommendation_policy"],
            "choice_counts": gena["choice_counts"],
            "shared_recommender_called": True,
            "inputs": ["GENA nutrition, biochemical, and mental-illness relation graph"],
            "sources": gena["sources"],
        },
    }
    per_seed = {
        "gbdt": gbdt["seeds"],
        "doflow": doflow["seeds"],
    }
    report = {
        "dataset": "comparisons/mh_sensitive_six_week/dataset",
        "evaluation": "45 held-out patients pooled across seeds 101, 202, 303; 70/15/15 patient splits per seed",
        "objective": "Daily cumulative 42-day oracle utility, GI weight 0.60 and MH weight 0.40",
        "selected_gbdt_architecture": gbdt.get("architecture", args.gbdt_architecture),
        "gbdt_results_source": str(gbdt_path.relative_to(ROOT)),
        "recommender": "same recommend_scores function for scored models",
        "models": models,
        "per_seed": per_seed,
        "gena_comparability": gena,
        "gena_scored_run": gena_run,
        "interpretation": "GENA was run through the shared recommend_scores selector as a graph-evidence-only neutral fallback. No intervention arm has a supported path to IBS or mood/depression utility evidence, so each receives zero risk and the selector's lexical tie break recommends NCC3001 for all patients. Its scored Top-1/regret therefore measure this neutral fallback policy, not a learned outcome model or evidence of NCC3001 benefit. GBDT and DoFlow use task-specific data interfaces; the GBDT result is not the original corrected_v2 food-model architecture.",
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    names = ["GBDT\nsix-week fit", "DoFlow\noriginal core", "GENA KG\nneutral fallback"]
    values = [models["gbdt_six_week_adapter"]["top1_pct"], models["doflow"]["top1_pct"], models["gena"]["top1_pct"]]
    colors = ["#3273b9", "#dc8d2f", "#49a284"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    bars = axes[0].bar(names, values, color=colors)
    axes[0].bar_label(bars, labels=[f"{x:.2f}%" for x in values], padding=3)
    axes[0].set_xticks(range(3), names)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Exact Top-1 (%)")
    axes[0].set_title("42-day oracle agreement")
    regrets = [models["gbdt_six_week_adapter"]["mean_regret"], models["doflow"]["mean_regret"], models["gena"]["mean_regret"]]
    bars = axes[1].bar(names, regrets, color=colors)
    axes[1].bar_label(bars, labels=[f"{x:.5f}" for x in regrets], padding=3)
    axes[1].set_xticks(range(3), names)
    axes[1].set_ylabel("Mean regret")
    axes[1].set_title("Lower is better")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle(f"Six-week dataset · GBDT {gbdt.get('architecture', args.gbdt_architecture)} · GENA neutral fallback")
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"recommendation_results.{ext}", dpi=180, facecolor="white")
    plt.close(fig)
    (HERE / "README.md").write_text(
        "# Six-week model-specific data adapters\n\n"
        "This report uses each model only with information represented in its supported inputs. "
        "GBDT and DoFlow score the three strategies through the same recommender. GENA was run through that selector as an evidence-only neutral fallback: its released 43,367-relation graph has no arm-to-IBS or arm-to-mood/depression paths, so all candidate risks are tied at zero and the shared lexical tie-break selects NCC3001 for every patient. The resulting Top-1/regret measure this fallback policy, not a learned patient outcome model or a treatment effect estimate. See the [GENA paper](https://doi.org/10.1016/j.jbi.2023.104460), [source database](https://github.com/ddlinh/gena-db), [adapter coverage audit](gena_adapter_audit.json), and [scored run](gena_scored_results.json).\n\n"
        f"DoFlow uses the official RNN/CNF source and the repository's existing four-node Adapter architecture. The three categorical strategies map to two binary intervention indicators; absent context is held at its neutral constant. The comparison's GBDT-labelled six-week adapter is technically a PyTorch MLP, not gradient-boosted trees; it was refit from scratch with the {gbdt.get('architecture', args.gbdt_architecture)} response architecture in [src/gbdt/synthetic/strategy_response.py](../../../../src/gbdt/synthetic/strategy_response.py). Select it with `run_gbdt_native.py --architecture {gbdt.get('architecture', args.gbdt_architecture)}`. To compare a freshly trained architecture to the fixed DoFlow and GENA runs, regenerate this report with `report.py --gbdt-architecture {gbdt.get('architecture', args.gbdt_architecture)}`. Non-default runs write to a separate `architecture_sweeps/` directory. This is task-specific and should not be read as corrected_v2 GBDT. Per-seed metrics, GENA comparability details, and provenance are in [results.json](results.json).\n\n"
        "For GENA only, missing graph paths are represented by neutral zero scores to define a transparent fallback policy; this does not claim a zero biological effect. The shared recommender's lexical tie-break then picks NCC3001.\n\n"
        "![Recommendation results](recommendation_results.png)\n"
    )
    print(json.dumps({name: {"status": row["status"], "top1_pct": row["top1_pct"], "mean_regret": row["mean_regret"]}
                      for name, row in models.items()}, indent=2))


if __name__ == "__main__":
    main()
