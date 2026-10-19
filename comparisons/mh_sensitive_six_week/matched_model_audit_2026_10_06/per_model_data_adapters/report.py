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
    parser.parse_args()
    gbdt_path = AUDIT / "six_week_models/native_population_gbdt/results.json"
    gbdt = json.loads(gbdt_path.read_text())
    nonlinear = json.loads((AUDIT / "six_week_models/joint_nonlinear/results.json").read_text())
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
        "gbdt_population_model": {
            "status": "scored; repository JointSymptomRiskModel population fit",
            "top1_pct": gbdt["pooled"]["top1_pct"],
            "mean_regret": gbdt["pooled"]["mean_regret"],
            "test_factual_rollout_mse": gbdt["pooled"]["test_factual_rollout_mse"],
            "architecture": gbdt["architecture"],
            "estimator_kind": gbdt["estimator_kind"],
            "inputs": gbdt["input_fields"],
            "strategy_encoding": gbdt["strategy_encoding"],
            "source": "run_population_gbdt.py; JointSymptomRiskModel / PatientParameters",
        },
        "joint_nonlinear_active": {
            "status": "best validation-ranked active fit; oracle-assisted training; fails factual-MSE fallback guardrail",
            "top1_pct": nonlinear["pooled_best_active"]["top1_pct"],
            "mean_regret": nonlinear["pooled_best_active"]["mean_regret"],
            "factual_mse": float(np.mean([r["best_active_test"]["factual_mse"] for r in nonlinear["seeds"]])),
            "estimator_kind": nonlinear["estimator_kind"],
            "supervision": nonlinear["supervision"],
            "outcome_weights": nonlinear["outcomes"],
            "source": "run_joint_nonlinear_six_week.py; explicit coefficients fit with joint_nonlinear_calibrated/models.py",
        },
        "joint_nonlinear_guarded": {
            "status": "source-method factual-MSE guardrail selection; persistence fallback selected on all seeds",
            "top1_pct": nonlinear["pooled"]["top1_pct"],
            "mean_regret": nonlinear["pooled"]["mean_regret"],
            "used_fallback_seeds": sum(bool(r["used_fallback"]) for r in nonlinear["seeds"]),
            "supervision": nonlinear["supervision"],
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
        "gbdt_population_model": gbdt["seeds"],
        "joint_nonlinear": nonlinear["seeds"],
        "doflow": doflow["seeds"],
    }
    report = {
        "dataset": "comparisons/mh_sensitive_six_week/dataset",
        "evaluation": "45 held-out patients pooled across seeds 101, 202, 303; 70/15/15 patient splits per seed",
        "objective": "Daily cumulative 42-day oracle utility, GI weight 0.60 and MH weight 0.40",
        "selected_gbdt_architecture": gbdt["architecture"],
        "joint_nonlinear_results_source": "six_week_models/joint_nonlinear/results.json",
        "gbdt_results_source": str(gbdt_path.relative_to(ROOT)),
        "recommender": "same recommend_scores function for scored models",
        "models": models,
        "per_seed": per_seed,
        "gena_comparability": gena,
        "gena_scored_run": gena_run,
        "interpretation": "The GBDT result uses the repository's native JointSymptomRiskModel / PatientParameters population model, adapted with categorical strategy indicators and no food-family or pathway priors. The supplementary joint nonlinear explicit-coefficient fit uses training split counterfactual oracle labels and must be interpreted as oracle-assisted, unlike factual-only population fitting; it trains both GI and MH outcomes and scores candidates at 0.60 GI / 0.40 MH. Every active nonlinear fit violates the source-method factual-MSE guardrail, so the guarded policy falls back to baseline persistence. Its best active fit is reported separately. Neither method uses a PyTorch neural-network model. DoFlow uses its native released RNN/CNF core and adapter. GENA is an evidence-only neutral fallback: no strategy has graph support to IBS or mood/depression, so its scores tie and the lexical selector chooses NCC3001. Top-1/regret are evaluated against the synthetic oracle and do not estimate clinical treatment effects.",
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    names = ["Native GBDT", "Joint NL\nactive*", "Joint NL\nguarded", "DoFlow", "GENA KG"]
    values = [models["gbdt_population_model"]["top1_pct"], models["joint_nonlinear_active"]["top1_pct"], models["joint_nonlinear_guarded"]["top1_pct"], models["doflow"]["top1_pct"], models["gena"]["top1_pct"]]
    colors = ["#3273b9", "#6c65aa", "#b1a9d2", "#dc8d2f", "#49a284"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    bars = axes[0].bar(names, values, color=colors)
    axes[0].bar_label(bars, labels=[f"{x:.2f}%" for x in values], padding=3)
    axes[0].set_xticks(range(5), names)
    axes[0].tick_params(axis="x", labelsize=10)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Exact Top-1 (%)")
    axes[0].set_title("42-day oracle agreement")
    regrets = [models["gbdt_population_model"]["mean_regret"], models["joint_nonlinear_active"]["mean_regret"], models["joint_nonlinear_guarded"]["mean_regret"], models["doflow"]["mean_regret"], models["gena"]["mean_regret"]]
    bars = axes[1].bar(names, regrets, color=colors)
    axes[1].bar_label(bars, labels=[f"{x:.5f}" for x in regrets], padding=3)
    axes[1].set_xticks(range(5), names)
    axes[1].tick_params(axis="x", labelsize=10)
    axes[1].set_ylabel("Mean regret")
    axes[1].set_title("Lower is better")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Six-week synthetic strategies · both GI and MH outcomes included")
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"recommendation_results.{ext}", dpi=180, facecolor="white")
    plt.close(fig)
    (HERE / "README.md").write_text(
        "# Six-week model-specific data adapters\n\n"
        "This report uses each model only with information represented in its supported inputs. "
        "GBDT and DoFlow score the three strategies through the same recommender. GENA was run through that selector as an evidence-only neutral fallback: its released 43,367-relation graph has no arm-to-IBS or arm-to-mood/depression paths, so all candidate risks are tied at zero and the shared lexical tie-break selects NCC3001 for every patient. The resulting Top-1/regret measure this fallback policy, not a learned patient outcome model or a treatment effect estimate. See the [GENA paper](https://doi.org/10.1016/j.jbi.2023.104460), [source database](https://github.com/ddlinh/gena-db), [adapter coverage audit](gena_adapter_audit.json), and [scored run](gena_scored_results.json).\n\n"
        "GBDT uses the repository's native `JointSymptomRiskModel` and `PatientParameters` population implementation, with logistic symptom and burden heads, categorical strategy indicators, and same-domain recurrence. Training includes Gaussian partial-pooling patient intercepts for the training patients; unseen validation and test patients receive the population prediction with their random effect set to zero. Strategy identities are categorical intervention indicators, not fabricated chemical compounds. Food-family and pathway priors, cross-domain coupling, and context effects are disabled because this dataset has no matching inputs for those components. Training uses factual weekly outcomes from training patients only; validation selects the epoch by open-loop six-week forecast error; choices are frozen before the test oracle is read. This run does not use a PyTorch model. Across 45 held-out patients, it scores 77.78% exact Top-1 with 0.001496 mean regret and chooses low-FODMAP for every patient. It can learn population-level arm-response associations and condition predictions on patient baseline/history; this run does not show that it learned individual causal treatment effects or used MH outcomes to personalize strategy selection. See [runner](../run_population_gbdt.py) and [saved native model parameters](../six_week_models/native_population_gbdt/).\n\n"
        "The supplementary joint nonlinear fit adapts [joint_nonlinear_calibrated](../../../joint_nonlinear_calibrated/) by using categorical strategies as the exposure axis and baseline GI, baseline MH, and week as state inputs with natural-spline interactions. It jointly optimizes explicit native and nonlinear correction coefficients from zero with L-BFGS-B, using factual training outcomes plus the training split's expected outcome oracle for all strategies. This is privileged oracle-assisted supervision, so it is not a like-for-like factual-only comparison. GI and MH are both present in the fitting loss; strategy scores use 0.60 GI + 0.40 MH. The best active validation-ranked fit reaches 77.78% Top-1 and 0.001496 regret, choosing low-FODMAP for all patients. The source method's factual-MSE guardrail rejects all active fits, so its guarded selection falls back to baseline persistence; both are shown separately in the chart and results. The implementation optimizes explicit coefficients and uses no PyTorch neural-network model. See [adapter](../run_joint_nonlinear_six_week.py) and [fit artifacts](../six_week_models/joint_nonlinear/).\n\n"
        "DoFlow uses the official RNN/CNF source and the repository's existing four-node Adapter architecture. The three strategies map to two binary intervention indicators; absent context is held at its neutral constant. Top-1 and regret compare recommendations with the synthetic 42-day oracle; they are not clinical treatment-effect estimates. Per-seed metrics and provenance are in [results.json](results.json).\n\n"
        "For GENA only, missing graph paths are represented by neutral zero scores to define a transparent fallback policy; this does not claim a zero biological effect. The shared recommender's lexical tie-break then picks NCC3001.\n\n"
        "![Recommendation results](recommendation_results.png)\n"
    )
    print(json.dumps({name: {"status": row["status"], "top1_pct": row["top1_pct"], "mean_regret": row["mean_regret"]}
                      for name, row in models.items()}, indent=2))


if __name__ == "__main__":
    main()
