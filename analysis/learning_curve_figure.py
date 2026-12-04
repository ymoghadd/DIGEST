"""Learning-curve figure for DIGEST over the number of training patients.

Usage: python -P -E learning_curve_figure.py LEARNING_CURVE_CSV REPORT_JSON OUT_DIR
LEARNING_CURVE_CSV comes from learning_curve_compute.py; REPORT_JSON is the saved
gbdt_pruned_components_comparison/report.json, which supplies the baselines
(trained on all 70 patients) as reference lines.
"""

import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("figstyle", Path(__file__).with_name("figstyle.py"))
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
import matplotlib.pyplot as plt

METRICS = (("top1", "Top-1 agreement (%)", 100), ("regret", "Expected regret", 1),
           ("factual_mse", "Factual next-step MSE", 1))
BASELINES = ("doflow", "g_transformer", "g_net", "causal_transformer")


def main():
    lc, report, out = map(Path, sys.argv[1:4])
    fs.apply()
    rows = list(csv.DictReader(open(lc)))
    ref = json.loads(report.read_text())["absolute_metrics_seed_cluster_bootstrap"]
    sizes = sorted({int(r["n_train"]) for r in rows})
    # Average replicates and scenarios within each seed cluster, then bootstrap seeds.
    cell = defaultdict(list)
    for r in rows:
        for metric, _, _ in METRICS:
            cell[(r["method"], int(r["n_train"]), metric, int(r["seed"]))].append(float(r[metric]))
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.4), gridspec_kw={"wspace": 0.42})
    out_rows = []
    for ax, (metric, ylabel, scale) in zip(axes, METRICS):
        for meth in ("gbdt", "population_only"):
            stats = []
            for n in sizes:
                seeds = sorted(s for (m, nn, mt, s) in cell if m == meth and nn == n and mt == metric)
                per_seed = np.array([np.mean(cell[(meth, n, metric, s)]) for s in seeds])
                stats.append(fs.cluster_boot(per_seed, np.arange(len(per_seed))))
                out_rows.append({"method": meth, "n_train": n, "metric": metric,
                                 "mean": stats[-1][0], "lo": stats[-1][1], "hi": stats[-1][2]})
            mean, lo, hi = (np.array([s[k] for s in stats]) * scale for k in range(3))
            pop = meth == "population_only"
            ax.plot(sizes, mean, marker="o", ms=3.6, color=fs.COLORS[meth], ls="--" if pop else "-",
                    mfc="white" if pop else fs.COLORS[meth], lw=1.5, label=fs.LABELS[meth], zorder=3)
            ax.fill_between(sizes, lo, hi, color=fs.COLORS[meth], alpha=0.15, lw=0)
        for b in BASELINES:
            v = ref[b][metric]["mean"] * scale
            ax.axhline(v, color=fs.COLORS[b], lw=1.0, ls=":", zorder=1, label=f"{fs.LABELS[b]} (all training patients)")
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Training patients per cohort")
        ax.set_ylabel(ylabel)
    for k, ax in enumerate(axes):
        fs.panel_label(ax, "abc"[k])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=6.5)
    fs.save(fig, out, "learning_curve_training_patients")
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    with open(tables / "learning_curve_training_patients.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)


if __name__ == "__main__":
    main()
