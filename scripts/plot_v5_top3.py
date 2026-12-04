#!/usr/bin/env python3
"""Report top-1/top-3 metrics from frozen v5 predictions with seed CIs.

This does not retrain comparison models or use oracle data for selection. It
refits only the Selected 2D population transition to produce a no-patient-
filter diagnostic, using the already frozen factual-validation setting.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_nutrition_fodmap_v5_comparison as comparison
from digest.synthetic import selected2d_nutrition_fodmap_v5 as selected2d

OUT = comparison.OUT
SELECTION = OUT / "frozen_selection.json"
METHODS = list(comparison.METHODS) + ["population_only"]
MODEL_METHODS = list(comparison.METHODS)
LABELS = {**comparison.LABELS, "population_only": "Selected 2D, no patient filter"}
COLORS = {**comparison.COLORS, "population_only": "#777777"}
SCENARIOS = comparison.SCENARIOS
SEEDS = comparison.SEEDS
METRICS = ("top1_agreement", "top3_inclusion", "top3_overlap", "top1_regret", "top3_regret")
BOOTSTRAPS = 20000


def metrics(pred, oracle):
    """Per-decision recommendation metrics; burden equally averages GI/MH."""
    pred_burden = np.asarray(pred, dtype=float).mean(axis=-1)
    true_burden = np.asarray(oracle, dtype=float).mean(axis=-1)
    action = pred_burden.argmin(axis=-1)
    order = np.argsort(true_burden, axis=-1)
    top3 = order[..., :3]
    top1_true = true_burden.min(axis=-1)
    chosen = np.take_along_axis(true_burden, action[..., None], axis=-1)[..., 0]
    included = np.any(action[..., None] == top3, axis=-1)
    pred_top3 = np.argsort(pred_burden, axis=-1)[..., :3]
    overlap = np.sum(pred_top3[..., :, None] == top3[..., None, :], axis=(-2, -1)) / 3.0
    predicted_top3_burden = np.take_along_axis(true_burden, pred_top3, axis=-1)
    return {
        "top1_agreement": (chosen <= top1_true + 1e-8).astype(float),
        "top3_inclusion": included.astype(float),
        "top3_overlap": overlap.astype(float),
        "top1_regret": chosen - top1_true,
        "top3_regret": predicted_top3_burden.min(axis=-1) - top1_true,
    }


def random_reference(oracle):
    """Exact expected metrics for uniform random actions/three-food sets."""
    truth = np.asarray(oracle, dtype=float).mean(axis=-1)
    n_foods = truth.shape[-1]
    ordered = np.sort(truth, axis=-1)
    minimum = ordered[..., 0]
    # A random top-1 pick is in the true top three with probability 3/F.
    inclusion = np.full(minimum.shape, min(3, n_foods) / n_foods)
    # For a uniformly sampled three-item set, the minimum is rank r with
    # C(F-r-1, 2) / C(F, 3) probability (r starts at zero).
    denominator = math.comb(n_foods, 3)
    expected_set_min = np.zeros_like(minimum)
    for rank in range(n_foods - 2):
        probability = math.comb(n_foods - rank - 1, 2) / denominator
        expected_set_min += ordered[..., rank] * probability
    return {
        "top1_agreement": np.full(minimum.shape, 1.0 / n_foods),
        "top3_inclusion": inclusion,
        "top3_overlap": np.full(minimum.shape, 3.0 / n_foods),
        "top1_regret": truth.mean(axis=-1) - minimum,
        "top3_regret": expected_set_min - minimum,
    }


def summarize_seed_clusters(seed_values, rng):
    values = np.asarray(seed_values, dtype=float)
    boot = np.asarray([rng.choice(values, len(values), replace=True).mean()
                       for _ in range(BOOTSTRAPS)])
    return {"estimate": float(values.mean()),
            "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "per_seed": values.tolist()}


def main():
    global OUT, SELECTION, SEEDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=comparison.DATA)
    parser.add_argument("--output", type=Path, default=comparison.OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=comparison.SEEDS)
    parser.add_argument("--simulator-filter-json", type=Path,
                        help="Optional independent v5 filter audit JSON containing top3_inclusion.")
    parser.add_argument("--charts-only", action="store_true",
                        help="Regenerate figures/tables from the existing top3_report.json without refitting population-only.")
    args = parser.parse_args()
    comparison.DATA = args.data.resolve()
    comparison.OUT = args.output.resolve()
    comparison.SEEDS = tuple(args.seeds)
    OUT = comparison.OUT
    SELECTION = OUT / "frozen_selection.json"
    SEEDS = comparison.SEEDS

    if args.charts_only:
        report = json.loads((OUT / "top3_report.json").read_text())
        report.pop("primary_metric_preregistered_for_this_report", None)
        report["primary_metric"] = "top1_agreement"
        report["primary_metric_status"] = (
            "Top-1 agreement was primary in the original comparison. This report now "
            "treats it as primary alongside the new top-3 diagnostics, but these cohorts "
            "were already examined; metric ordering must be fixed before fresh confirmation.")
        report["fresh_seed_confirmation"] = (
            "Not completed. The saved comparison is not input- or tuning-budget matched. "
            "A preliminary seed-404 execution was stopped after that audit and before the "
            "full test prediction freeze; it produced no oracle-scored comparison. Do not "
            "present that partial run as confirmation.")
        if args.simulator_filter_json:
            filter_doc = json.loads(args.simulator_filter_json.read_text())
            value = filter_doc["top3_inclusion"]
            report["references"]["simulator_aware_filter"] = float(
                value if isinstance(value, (int, float)) else value["estimate"])
            report["references"]["simulator_aware_filter_status"] = str(args.simulator_filter_json)
        (OUT / "top3_report.json").write_text(json.dumps(report, indent=2) + "\n")
        write_charts(report)
        write_table(report)
        return

    selection = json.loads(SELECTION.read_text())
    cohorts = [f"{scenario}_{seed}" for scenario in SCENARIOS for seed in SEEDS]
    cohort_values = {m: {key: {} for key in cohorts} for m in METHODS}

    for cohort in cohorts:
        folder, manifest, raw, contexts, actions = comparison.load_cohort(cohort)
        entry = selection["cohorts"][cohort]
        path = ROOT / entry["prediction_path"]
        if comparison.digest(path) != entry["prediction_sha256"]:
            raise ValueError(f"Frozen prediction hash mismatch: {cohort}")
        ids = np.asarray(manifest["splits"]["test"], dtype=int)
        if not np.array_equal(ids, np.asarray(entry["test_patient_ids"])):
            raise ValueError(f"Test patient order mismatch: {cohort}")
        with np.load(path) as archive:
            predictions = {method: archive[method] for method in comparison.METHODS}
        with np.load(folder / "oracle.npz") as archive:
            oracle = archive["means"][ids]

        setting = entry["selected2d"]["setting"]
        foods, _ = selected2d.catalog_features(json.loads((comparison.DATA / "food_catalog.json").read_text()))
        population = selected2d.fit_population(
            raw, contexts, actions, np.asarray(manifest["splits"]["train"], int),
            foods, setting["decay"], setting["ridge"])
        predictions["population_only"] = selected2d.predict_population_only(
            raw, contexts, actions, ids, foods, population)

        for method in METHODS:
            cohort_values[method][cohort] = metrics(predictions[method], oracle)
        cohort_values.setdefault("random", {})[cohort] = random_reference(oracle)

    # Aggregate at seed level: all three scenarios are paired within a seed
    # cluster, and each seed contributes equally to inference.
    methods_plus_random = METHODS + ["random"]
    seed_metrics = {m: {metric: [] for metric in METRICS} for m in methods_plus_random}
    for method in methods_plus_random:
        for seed in SEEDS:
            parts = [cohort_values[method][f"{scenario}_{seed}"] for scenario in SCENARIOS]
            for metric in METRICS:
                seed_metrics[method][metric].append(float(np.concatenate(
                    [part[metric].ravel() for part in parts]).mean()))

    rng = np.random.default_rng(503151)
    overall = {m: {metric: summarize_seed_clusters(seed_metrics[m][metric], rng)
                   for metric in METRICS} for m in methods_plus_random}
    paired = {}
    reference = "selected2d"
    for method in methods_plus_random:
        if method == reference:
            continue
        paired[method] = {}
        for metric in METRICS:
            delta = np.asarray(seed_metrics[method][metric]) - np.asarray(seed_metrics[reference][metric])
            paired[method][metric] = summarize_seed_clusters(delta, rng)

    population_ref = {}
    for metric in METRICS:
        population_ref[metric] = overall["population_only"][metric]["estimate"]
    random_ref = {metric: overall["random"][metric]["estimate"] for metric in METRICS}
    filter_ref = None
    if args.simulator_filter_json:
        filter_doc = json.loads(args.simulator_filter_json.read_text())
        filter_ref = float(filter_doc["top3_inclusion"] if isinstance(filter_doc["top3_inclusion"], (int, float))
                           else filter_doc["top3_inclusion"]["estimate"])

    report = {
        "status": "development; these saved v5 cohorts and oracle outcomes were previously examined",
        "fresh_seed_confirmation": "Not completed. The saved comparison is not input- or tuning-budget matched. A preliminary seed-404 execution was stopped after that audit and before the full test prediction freeze; the new seed-404 batch has no oracle-scored report and should not be presented as confirmation.",
        "primary_metric": "top1_agreement",
        "primary_metric_status": "Top-1 agreement was primary in the original comparison. This report now treats it as primary alongside the new top-3 diagnostics, but the saved cohorts were already examined; metric ordering must be fixed before fresh confirmation.",
        "secondary_metrics": ["top3_inclusion", "top3_overlap", "top1_regret", "top3_regret"],
        "interval_method": "percentile bootstrap over 15 seed clusters; each cluster pairs No Predictive, Weak, and Moderate cohorts",
        "baseline_fairness_audit": {
            "food_descriptors": "All scored methods use all 16 non-aggregate standardized food descriptors, although DoFlow re-encodes them as four dose plus twelve evidence channels. Neural adaptations also use a learned food-category/action embedding.",
            "context": "Not exactly matched. Selected 2D uses the time-varying scalar context plus four selected baseline phenotype drivers; DoFlow receives the scalar context, all 20 phenotype drivers, and food evidence streams; the neural baselines receive the full context tensor and static phenotype inputs.",
            "selection": "Every method selects by factual validation probability MSE only; no oracle outcome is used for tuning or checkpoint choice.",
            "tuning_budget": "Not matched. Selected 2D evaluates 16 closed-form configurations; DoFlow evaluates 4 configurations (50/150 epochs x 15/32 hidden units); G-Transformer and G-Net each evaluate 2 architecture configurations up to 80 epochs with patience 10; Causal Transformer evaluates 2 configurations up to 50 epochs with patience 8. Neural baselines may be under-tuned at 70 training patients/cohort.",
            "interpretation": "The current benchmark is an adaptation comparison, not a fully input- and compute-matched architecture comparison."
        },
        "references": {
            "population_only": "Selected 2D population transition refit on each cohort's factual training set with that cohort's frozen validation-selected decay/ridge; patient coefficients are omitted while factual exposure memory still advances.",
            "random_policy": "Exact expectation under a uniform random choice/set over the 36 foods.",
            "simulator_aware_filter": filter_ref,
            "simulator_aware_filter_status": "No v5 simulator-aware filtering audit is present in the saved results. No filter line is fabricated; pass --simulator-filter-json after a factual-prefix v5 filter audit is computed."
        },
        "overall": overall, "paired_difference_vs_selected2d": paired,
        "population_only_reference": population_ref,
        "random_reference": random_ref,
        "n_cohorts": len(cohorts), "n_decisions": 19575,
        "cohorts": cohorts,
    }
    (OUT / "top3_report.json").write_text(json.dumps(report, indent=2) + "\n")
    write_charts(report)
    write_table(report)
    print(json.dumps({m: {k: v["estimate"] for k, v in row.items()}
                      for m, row in overall.items()}, indent=2))


def write_charts(report):
    methods = MODEL_METHODS
    labels = [LABELS[m] for m in methods]
    vals = np.asarray([report["overall"][m]["top3_inclusion"]["estimate"] * 100
                       for m in methods])
    cis = np.asarray([report["overall"][m]["top3_inclusion"]["ci95"] for m in methods]) * 100
    yerr = np.vstack([vals - cis[:, 0], cis[:, 1] - vals])
    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = np.arange(len(methods))
    bars = ax.bar(x, vals, color=[COLORS[m] for m in methods], alpha=.9)
    ax.errorbar(x, vals, yerr=yerr, fmt="none", ecolor="#222222", capsize=4, lw=1.2)
    for bar, value in zip(bars, vals):
        ax.annotate(f"{value:.1f}%", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
    random_line = report["random_reference"]["top3_inclusion"] * 100
    ax.axhline(random_line, color="black", linestyle="--", linewidth=1.3,
               label=f"Random policy: {random_line:.1f}%")
    population_line = report["population_only_reference"]["top3_inclusion"] * 100
    ax.axhline(population_line, color="#777777", linestyle="-.", linewidth=1.3,
               label=f"Population only: {population_line:.1f}%")
    filter_ref = report["references"]["simulator_aware_filter"]
    if filter_ref is not None:
        ax.axhline(filter_ref * 100, color="#7b3294", linestyle=":", linewidth=1.5,
                   label=f"Simulator-aware filter: {filter_ref:.1%}")
    else:
        ax.text(.99, .98, "Simulator-aware filter reference not computed for v5",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#7b3294")
    ax.set_xticks(x, labels, rotation=24, ha="right")
    ax.set_ylabel("Top-1 prediction inside oracle top three (%)")
    ax.set_title("Top-three inclusion (development cohorts; seed-cluster 95% CI)")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8); ax.margins(y=.2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"top3_inclusion_intervals.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.8))
    vals = np.asarray([report["overall"][m]["top3_overlap"]["estimate"] * 100
                       for m in methods])
    cis = np.asarray([report["overall"][m]["top3_overlap"]["ci95"] for m in methods]) * 100
    ax.bar(x, vals, color=[COLORS[m] for m in methods], alpha=.9)
    ax.errorbar(x, vals, yerr=np.vstack([vals-cis[:, 0], cis[:, 1]-vals]),
                fmt="none", ecolor="#222222", capsize=4, lw=1.2)
    ax.axhline(report["random_reference"]["top3_overlap"]*100, color="black",
               linestyle="--", linewidth=1.3, label="Random top-three set: 8.3%")
    ax.axhline(report["population_only_reference"]["top3_overlap"]*100,
               color="#777777", linestyle="-.", linewidth=1.3,
               label=f"Population only: {report['population_only_reference']['top3_overlap']:.1%}")
    ax.set_xticks(x, labels, rotation=24, ha="right")
    ax.set_ylabel("Predicted/oracle top-three overlap (%)")
    ax.set_title("Top-three set overlap (development cohorts; seed-cluster 95% CI)")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8); ax.margins(y=.18)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"top3_overlap_intervals.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(17, 5.6))
    for ax, metric, title, percentage in (
        (axs[0], "top1_agreement", "Primary: top-1 agreement", True),
        (axs[1], "top3_inclusion", "Secondary: top-3 inclusion", True),
        (axs[2], "top1_regret", "Top-1 oracle regret", False),
    ):
        raw_values = np.asarray([report["overall"][m][metric]["estimate"] for m in methods])
        raw_ci = np.asarray([report["overall"][m][metric]["ci95"] for m in methods])
        scale = 100 if percentage else 1
        values, interval = raw_values * scale, raw_ci * scale
        positions = np.arange(len(methods))
        bars = ax.bar(positions, values, color=[COLORS[m] for m in methods], alpha=.9)
        ax.errorbar(positions, values,
                    yerr=np.vstack([values-interval[:, 0], interval[:, 1]-values]),
                    fmt="none", ecolor="#222222", capsize=3, lw=1.0)
        for bar, value in zip(bars, values):
            label = f"{value:.1f}%" if percentage else f"{value:.3f}"
            ax.annotate(label, (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
        random_value = report["random_reference"][metric] * scale
        ax.axhline(random_value, color="black", linestyle="--", linewidth=1.1,
                   label=f"Random: {random_value:.1f}%" if percentage else f"Random: {random_value:.3f}")
        population_value = report["population_only_reference"][metric] * scale
        ax.axhline(population_value, color="#777777", linestyle="-.", linewidth=1.1,
                   label=(f"Population only: {population_value:.1f}%" if percentage
                          else f"Population only: {population_value:.3f}"))
        if metric == "top3_inclusion":
            filter_value = report["references"]["simulator_aware_filter"]
            if filter_value is not None:
                ax.axhline(filter_value * 100, color="#7b3294", linestyle=":",
                           linewidth=1.4, label=f"Simulator-aware filter: {filter_value:.1%}")
            else:
                ax.text(.99, .98, "Simulator-aware filter unavailable",
                        transform=ax.transAxes, ha="right", va="top", fontsize=7,
                        color="#7b3294")
        ax.set_xticks(positions, labels, rotation=45, ha="right")
        ax.set_title(title); ax.grid(axis="y", alpha=.22); ax.legend(fontsize=7)
        ax.margins(y=.22)
    fig.suptitle("v5 development cohort metrics · 95% seed-cluster intervals")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"top1_top3_regret_intervals.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_table(report):
    lines = [
        "# v5 Top-1 and Top-3 Results (Development Cohorts)", "",
        "**Primary metric: top-1 oracle agreement.** It was primary in the original v5 comparison; top-3 inclusion and set overlap are secondary, more lenient diagnostics. This ordering is documented after these cohorts were examined, so it is not a preregistration for this batch. Freeze it before evaluating fresh confirmation. Regret is reported alongside agreement because agreement alone does not show the cost of a wrong action.", "",
        "These are the saved v5 cohorts (seeds 303101–303115 across No Predictive, Weak, and Moderate), previously examined for model comparison and oracle outcomes. Treat all scores here as development diagnostics; they are not fresh confirmation.", "",
        "Fresh-seed status: no complete confirmation has been run. A preliminary 404101–404115 job was stopped after the fairness audit and before predictions were frozen for all cohorts; it produced no oracle-scored comparison. Do not cite that partial run as validation.", "",
        "Each 95% interval resamples the 15 seed clusters, where a cluster contains the three scenario cohorts at a shared seed. Paired differences are model minus Selected 2D, computed within each seed before bootstrap.", "",
        "| Model/reference | Top-1 agreement (95% CI) | Top-3 inclusion (95% CI) | Top-3 set overlap (95% CI) | Top-1 regret (95% CI) | Top-3 regret (95% CI) | Δ top-1 vs Selected 2D [paired 95% CI] | Δ top-1 regret [paired 95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS + ["random"]:
        label = LABELS[method] if method in LABELS else "Uniform random reference"
        cells = []
        for metric in METRICS:
            row = report["overall"][method][metric]
            if metric.endswith("agreement") or metric in ("top3_inclusion", "top3_overlap"):
                cells.append(f"{row['estimate']:.2%} [{row['ci95'][0]:.2%}, {row['ci95'][1]:.2%}]")
            else:
                cells.append(f"{row['estimate']:.6f} [{row['ci95'][0]:.6f}, {row['ci95'][1]:.6f}]")
        if method == "selected2d":
            dt1 = "—"; dr = "—"
        else:
            a = report["paired_difference_vs_selected2d"][method]["top1_agreement"]
            r = report["paired_difference_vs_selected2d"][method]["top1_regret"]
            dt1 = f"{a['estimate']*100:+.2f} pp [{a['ci95'][0]*100:+.2f}, {a['ci95'][1]*100:+.2f}]"
            dr = f"{r['estimate']:+.5f} [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}]"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {dt1} | {dr} |")
    lines += [
        "", "## Reference interpretation", "",
        "Population-only is the Selected 2D population transition refit on each cohort's factual training split with its frozen validation-selected decay/ridge; it keeps factual exposure-memory updates but sets patient response to zero. Random-policy values are exact expectations over uniform choices among 36 foods. The v5 saved results contain no simulator-aware factual-prefix filter audit, so a simulator-filter reference is not plotted or inferred from another dataset.", "",
        "## Baseline fairness audit", "",
        "All five compared methods receive the same 16 non-aggregate food descriptors, although DoFlow maps them into four dose and twelve evidence channels and the neural models additionally use categorical action embeddings. Context is not exactly matched: Selected 2D uses scalar time-varying context and four selected phenotype drivers; DoFlow receives scalar context, all 20 phenotype channels, and exposure evidence; the neural adapters receive the full context/static phenotype inputs. All model selection uses factual validation probability MSE only, but tuning budgets differ: Selected 2D has 16 closed-form settings; DoFlow has four settings; G-Transformer, G-Net, and Causal Transformer each have two settings, with different epoch/patience limits. Thus these are benchmark adaptations, not input- and compute-matched comparisons, and neural under-tuning is possible with 70 training patients per cohort.", "",
        "The frozen results remain useful as development evidence, but fair confirmatory comparison requires a prespecified common context representation and a broader, documented neural tuning budget, followed by a new seed batch.", "",
        "See [`top3_report.json`](top3_report.json), [`top1_top3_regret_intervals.png`](top1_top3_regret_intervals.png), [`top3_inclusion_intervals.png`](top3_inclusion_intervals.png), and [`top3_overlap_intervals.png`](top3_overlap_intervals.png). Recompute from frozen model predictions with `python scripts/plot_v5_top3.py`.",
    ]
    (OUT / "top3_results.md").write_text("\n".join(lines) + "\n")
    readme = OUT / "README.md"
    content = readme.read_text()
    marker = "## Top-three recommendation diagnostics"
    if marker in content:
        content = content[:content.index(marker)].rstrip() + "\n\n"
    content += "## Top-three recommendation diagnostics\n\n"
    content += "The top-three report declares top-1 oracle agreement as its primary metric and reports top-3 inclusion/overlap with top-1 agreement and regret in one table, using paired seed-cluster intervals. These are development results on previously examined v5 cohorts. The baseline audit found shared food descriptors and factual-validation selection, but not identical context inputs or tuning budgets; see [`top3_results.md`](top3_results.md).\n\n"
    content += "![Top-three inclusion with seed-cluster intervals](top3_inclusion_intervals.png)\n\n"
    content += "![Top-three set overlap with seed-cluster intervals](top3_overlap_intervals.png)\n\n"
    content += "![Primary top-1 agreement, secondary top-three inclusion, and regret](top1_top3_regret_intervals.png)\n\n"
    content += "The exact table and differences are in [`top3_results.md`](top3_results.md); machine-readable estimates are in [`top3_report.json`](top3_report.json). The saved v5 comparison has no simulator-aware filter score, so the chart records that reference as unavailable.\n"
    readme.write_text(content)


if __name__ == "__main__":
    main()
