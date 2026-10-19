"""Add saved v4 population/adapted model margin curves to the oracle audit."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path("artifacts/synthetic-oracle-ceiling-v4")
    rec_root = Path("artifacts/synthetic-recommendation-v4")
    report_path = root / "audit.json"
    report = json.loads(report_path.read_text())
    report["comparison_scope"] = {
        "audit_dataset": "synthetic gut-brain simulator v4, seed 2026, 100 patients, 50 observations, 20 held-out patients, six synthetic foods, 49 test decisions per patient (980 decisions/scenario)",
        "model_curves": "Population and hierarchical-adapted GBDT recommendation checkpoints evaluated on the matching gut-brain v4 scenario files; true-model and noisy-oracle curves are simulator diagnostics.",
        "not_comparable_to": "comparisons/mh_sensitive_six_week: separate generator/cohort, seeds 101/202/303, three intervention arms, one patient-level decision, and different outcome/oracle definition.",
        "null_definition": "All four cross-domain coupling coefficients are zero. Food effects, patient food sensitivity, persistence, context effects, and observation noise remain active; Null does not mean no food effect.",
        "six_week_current_saved_test_n": "45 patient decisions per scenario in all_model_response_heterogeneity_comparison.json; this does not match the v4 980-decision transition evaluation.",
    }
    for scenario, result in report["scenarios"].items():
        rows = result["rows"]
        margins = np.asarray([r["oracle_gap"] for r in rows])
        edges = np.unique(np.quantile(margins, np.linspace(0, 1, 11)))
        curves = {name: result["margin_curves"][name]
                  for name in ("true_model", "noisy_oracle")}
        rec_path = rec_root / scenario / "recommendations.json"
        if rec_path.exists():
            payload = json.loads(rec_path.read_text())
            for model in ("population", "adapted"):
                source = payload["evaluation"]["test"][model]["rows"]
                lookup = {(r["patient_id"], r["target_index"]): r for r in source}
                points = []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    selected = [r for r in rows if lo <= r["oracle_gap"] <= hi
                                and (r["patient_id"], r["target_index"]) in lookup]
                    if selected:
                        points.append({
                            "mean_margin": float(np.mean([r["oracle_gap"] for r in selected])),
                            "count": len(selected),
                            "accuracy": float(np.mean([
                                lookup[(r["patient_id"], r["target_index"])]["hit"]
                                for r in selected])),
                        })
                curves[model] = points
        result["margin_curves"] = curves
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for model, points in curves.items():
            ax.plot([p["mean_margin"] for p in points], [p["accuracy"] for p in points],
                    marker="o", label=model)
        ax.set(xlabel="True expected-burden oracle margin (top-two gap)",
               ylabel="Agreement with clean oracle", ylim=(0, 1.02),
               title=f"{scenario}: recommendation agreement by oracle margin")
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(root / f"{scenario}_margin_curve.png", dpi=160); plt.close(fig)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Updated {report_path} and scenario margin plots")


if __name__ == "__main__":
    main()
