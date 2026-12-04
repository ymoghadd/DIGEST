"""Figures for the similar-patient cold-start and meta-learned prior study.

Usage: python -P -E coldstart_figures.py COLDSTART_NPZ SELECTION_JSON OUT_DIR
"""

import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("figstyle", Path(__file__).with_name("figstyle.py"))
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
import matplotlib.pyplot as plt

VARIANTS = ("zero", "meta_global", "meta_pheno", "knn_point", "knn_bayes")
LABELS = {"zero": "Current DIGEST (zero prior)", "meta_global": "Meta-learned global prior",
          "meta_pheno": "Phenotype-regressed prior", "knn_point": "Similar patients, point",
          "knn_bayes": "Similar patients, Bayesian"}
COLORS = dict(zip(VARIANTS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")))
MARKERS = dict(zip(VARIANTS, ("o", "s", "^", "D", "v")))


def main():
    rec, sel, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    r = dict(np.load(rec))
    selection = json.loads(sel.read_text())
    seeds, scen, t = r["seed"], r["scenario"], r["t"]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), gridspec_kw={"wspace": 0.45})

    # (a) Paired regret difference vs current DIGEST, by scenario (negative = better).
    ax = axes[0]
    for k, v in enumerate(VARIANTS[1:]):
        vals = []
        for s in range(3):
            mask = scen == s
            d = r[f"{v}_regret"][mask] - r["zero_regret"][mask]
            vals.append(fs.cluster_boot(d, seeds[mask]))
            rows.append({"analysis": "paired_regret_vs_zero", "variant": v, "group": fs.SCENARIO_LABELS[s],
                         "mean": vals[-1][0], "lo": vals[-1][1], "hi": vals[-1][2]})
        mean = np.array([x[0] for x in vals]); lo = np.array([x[1] for x in vals]); hi = np.array([x[2] for x in vals])
        xs = np.arange(3) + (k - 1.5) * 0.17
        ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt=MARKERS[v], color=COLORS[v], ms=3.8, lw=1.1,
                    capsize=0, label=LABELS[v])
    ax.axhline(0, color=fs.INK2, lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(fs.SCENARIO_LABELS)
    ax.set_ylabel("Regret minus current DIGEST\n(negative is better)")
    ax.grid(axis="x", visible=False)
    fs.panel_label(ax, "a")

    # (b) Cold start: regret over the first decisions.
    ax = axes[1]
    bins = np.minimum(t // 2, 7)
    labels = ["0–1", "2–3", "4–5", "6–7", "8–9", "10–11", "12–13", "14+"]
    for v in VARIANTS:
        vals = [fs.cluster_boot(r[f"{v}_regret"][bins == b], seeds[bins == b]) for b in range(8)]
        mean = np.array([x[0] for x in vals])
        ax.plot(range(8), mean, marker=MARKERS[v], ms=3.2, color=COLORS[v], lw=1.3,
                zorder=3 if v == "zero" else 2)
        if v == "zero":
            ax.fill_between(range(8), [x[1] for x in vals], [x[2] for x in vals], color=COLORS[v], alpha=0.15, lw=0)
        rows += [{"analysis": "regret_by_decision", "variant": v, "group": labels[b], "mean": x[0], "lo": x[1],
                  "hi": x[2]} for b, x in enumerate(vals)]
    ax.set_xticks(range(8)); ax.set_xticklabels(labels, fontsize=6)
    ax.set_xlabel("Decision index t (cold start on the left)"); ax.set_ylabel("Expected regret")
    fs.panel_label(ax, "b")

    # (c) Calibration of 90% logit-scale intervals over decisions (GI and MH averaged).
    ax = axes[2]
    for v in VARIANTS:
        cov = 0.5 * (r[f"{v}_cov_gi"] + r[f"{v}_cov_mh"])
        vals = [fs.cluster_boot(cov[bins == b], seeds[bins == b]) for b in range(8)]
        ax.plot(range(8), np.array([x[0] for x in vals]) * 100, marker=MARKERS[v], ms=3.2, color=COLORS[v], lw=1.3)
        rows += [{"analysis": "interval_coverage_by_decision", "variant": v, "group": labels[b], "mean": x[0],
                  "lo": x[1], "hi": x[2]} for b, x in enumerate(vals)]
    ax.axhline(90, color=fs.INK2, lw=0.8, ls=":")
    ax.set_xticks(range(8)); ax.set_xticklabels(labels, fontsize=6)
    ax.set_xlabel("Decision index t"); ax.set_ylabel("Coverage of 90% interval (%)")
    fs.panel_label(ax, "c")
    handles = [plt.Line2D([], [], color=COLORS[v], marker=MARKERS[v], ms=3.8, lw=1.3, label=LABELS[v]) for v in VARIANTS]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=6.5)
    fs.save(fig, out, "coldstart_priors")

    # Overall summary and paired differences.
    summary = []
    for v in VARIANTS:
        row = {"variant": v}
        for metric in ("top1", "regret", "sqerr", "cov_gi", "cov_mh"):
            m, lo, hi = fs.cluster_boot(r[f"{v}_{metric}"], seeds)
            row[metric] = m; row[f"{metric}_lo"] = lo; row[f"{metric}_hi"] = hi
        early = t < 5
        row["early_regret"] = r[f"{v}_regret"][early].mean()
        for metric in ("top1", "regret"):
            d = fs.cluster_boot(r[f"{v}_{metric}"] - r[f"zero_{metric}"], seeds)
            row[f"d_{metric}"] = d[0]; row[f"d_{metric}_lo"] = d[1]; row[f"d_{metric}_hi"] = d[2]
        d = fs.cluster_boot((r[f"{v}_regret"] - r["zero_regret"])[early], seeds[early])
        row["d_early_regret"], row["d_early_regret_lo"], row["d_early_regret_hi"] = d
        summary.append(row)
    with open(tables / "coldstart_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    with open(tables / "coldstart_figure_data.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    picks = {v: Counter((s[v]["k"], s[v]["tau"], s[v]["rho"]) for s in selection.values()) for v in VARIANTS[1:]}
    for row in summary:
        print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()})
    for v, c in picks.items():
        print(v, c.most_common(4))


if __name__ == "__main__":
    main()
