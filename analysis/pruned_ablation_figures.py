"""Figures for the refitted DIGEST component ablations.

Usage: python -P -E pruned_ablation_figures.py ABLATION_NPZ OUT_DIR
Writes the five figures referenced in the ablation sections of main.tex, plus
CSV tables. Intervals are 95% percentile bootstraps over the 15 seed clusters,
keeping the three scenarios paired.
"""

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("figstyle", Path(__file__).with_name("figstyle.py"))
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
import matplotlib.pyplot as plt

ROWS = (("full", "DIGEST (full; online ridge)"),
        ("no_personalization", "No personalization (population refit)"),
        ("no_food_context", "No food×context terms"),
        ("linear_food", "Linear food terms only"),
        ("no_positive_part", "No positive-part food terms"),
        ("no_squared", "No squared food terms"),
        ("no_pairwise", "No pairwise food terms"),
        ("no_fodmap", "No FODMAP features"),
        ("no_drivers", "No baseline drivers"))
METRICS = {"top1": ("Top-1 agreement (%)", 100), "top3": ("Top-3 inclusion (%)", 100),
           "top5": ("Top-5 inclusion (%)", 100), "regret": ("Top-1 regret", 1),
           "sqerr": ("Factual MSE", 1)}


def dots(ax, values, labels, xlabel, ref=None, zero=False):
    ys = np.arange(len(values))[::-1]
    mean = np.array([v[0] for v in values]); lo = np.array([v[1] for v in values]); hi = np.array([v[2] for v in values])
    colors = [fs.INK if lab.startswith("DIGEST") else fs.COLORS["gbdt"] for lab in labels]
    for y, mu, l, h, c in zip(ys, mean, lo, hi, colors):
        ax.plot([l, h], [y, y], color=c, lw=1.2, solid_capstyle="round")
        ax.plot(mu, y, "o", color=c, ms=4.2, zorder=3)
    if ref is not None:
        ax.axvline(ref, color=fs.INK2, lw=0.8, ls=":")
    if zero:
        ax.axvline(0, color=fs.INK2, lw=0.8)
    ax.set_yticks(ys)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def bars(ax, values, labels, xlabel, ref=None, zero=False):
    """Horizontal bars with 95% interval whiskers; the full model is drawn in ink."""
    ys = np.arange(len(values))[::-1]
    mean = np.array([v[0] for v in values]); lo = np.array([v[1] for v in values]); hi = np.array([v[2] for v in values])
    colors = [fs.INK2 if lab.startswith("DIGEST") else fs.COLORS["gbdt"] for lab in labels]
    ax.barh(ys, mean, height=0.62, color=colors, lw=0, zorder=2)
    ax.errorbar(mean, ys, xerr=[mean - lo, hi - mean], fmt="none", ecolor=fs.INK, elinewidth=0.9, capsize=2.2,
                zorder=3)
    span = np.nanmax(hi) - min(0, np.nanmin(lo))
    for y, mu, h, l in zip(ys, mean, hi, lo):
        tiny = abs(mu) < 0.05 * span and abs(mu) < 1 and round(mu, 4) == 0
        right = mu >= 0 or tiny
        x = h + 0.02 * span if right else l - 0.02 * span
        text = "≈0" if tiny else (f"{mu:.2f}" if abs(mu) >= 1 else f"{mu:.4f}")
        ax.text(x, y, text, va="center", ha="left" if right else "right", fontsize=5.8, color=fs.INK2)
    if ref is not None:
        ax.axvline(ref, color=fs.INK2, lw=0.8, ls=":", zorder=4)
    if zero:
        ax.axvline(0, color=fs.INK2, lw=0.8, zorder=4)
    ax.set_yticks(ys)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def main():
    rec, out = Path(sys.argv[1]), Path(sys.argv[2])
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    r = np.load(rec)
    seeds = r["seed"]
    keys = [k for k, _ in ROWS]
    labels = [lab for _, lab in ROWS]
    absolute, paired, rows = {}, {}, []
    for metric, (_, scale) in METRICS.items():
        absolute[metric] = [tuple(x * scale for x in fs.cluster_boot(r[f"{k}_{metric}"], seeds, n_boot=10000, seed=20261106)) for k in keys]
        paired[metric] = [tuple(x * scale for x in fs.cluster_boot(r[f"{k}_{metric}"] - r[f"full_{metric}"], seeds, n_boot=10000, seed=20261106))
                          for k in keys[1:]]
        for k, a in zip(keys, absolute[metric]):
            rows.append({"variant": k, "metric": metric, "kind": "absolute", "mean": a[0], "lo": a[1], "hi": a[2]})
        for k, p in zip(keys[1:], paired[metric]):
            rows.append({"variant": k, "metric": metric, "kind": "variant_minus_full", "mean": p[0],
                         "lo": p[1], "hi": p[2]})

    def panel_figure(metrics, name, kind, draw=None):
        draw = draw or dots
        fig, axes = plt.subplots(1, len(metrics), figsize=(6.9, 2.9), sharey=True,
                                 gridspec_kw={"wspace": 0.16 if draw is dots else 0.3})
        for k, (ax, metric) in enumerate(zip(np.atleast_1d(axes), metrics)):
            title, _ = METRICS[metric]
            if kind == "absolute":
                draw(ax, absolute[metric], labels, title, ref=absolute[metric][0][0])
                if draw is bars and metric.startswith("top"):
                    lo_lim = min(v[1] for v in absolute[metric])
                    ax.set_xlim(max(0, lo_lim - 8), None)
                if k == 0:
                    ax.set_yticklabels(labels, fontsize=6.6)
                else:
                    ax.tick_params(labelleft=False)
            else:
                unit = " (pp)" if METRICS[metric][1] == 100 else ""
                draw(ax, paired[metric], labels[1:], f"{title.split(' (')[0]}: variant − full{unit}", zero=True)
                if k == 0:
                    ax.set_yticklabels(labels[1:], fontsize=6.6)
                else:
                    ax.tick_params(labelleft=False)
            fs.panel_label(ax, "abc"[k])
        fs.save(fig, out, name)

    panel_figure(("top1", "top3", "top5"), "ablation_ranking_metrics", "absolute")
    panel_figure(("regret", "sqerr"), "ablation_prediction_error_metrics", "absolute")
    panel_figure(("top1", "top3", "top5"), "paired_ablation_ranking_differences", "paired")
    panel_figure(("regret", "sqerr"), "paired_ablation_error_differences", "paired")
    panel_figure(("top1", "top3", "top5"), "ablation_ranking_metrics_bars", "absolute", bars)
    panel_figure(("regret", "sqerr"), "ablation_prediction_error_metrics_bars", "absolute", bars)
    panel_figure(("top1", "top3", "top5"), "paired_ablation_ranking_differences_bars", "paired", bars)
    panel_figure(("regret", "sqerr"), "paired_ablation_error_differences_bars", "paired", bars)

    # Prediction sensitivity: mean absolute change versus full DIGEST.
    shift = {}
    for q in ("shift_gi", "shift_mh", "shift_burden", "changed"):
        shift[q] = [tuple(x * 100 for x in fs.cluster_boot(r[f"{k}_{q}"], seeds, n_boot=10000, seed=20261106)) for k in keys[1:]]
        for k, s in zip(keys[1:], shift[q]):
            rows.append({"variant": k, "metric": q, "kind": "vs_full_pp", "mean": s[0], "lo": s[1], "hi": s[2]})
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.9), sharey=True, gridspec_kw={"wspace": 0.12})
    titles = ("GI probability (pp)", "MH probability (pp)", "Burden (pp)", "Decisions with a\ndifferent top food (%)")
    for k, (ax, q, t) in enumerate(zip(axes, ("shift_gi", "shift_mh", "shift_burden", "changed"), titles)):
        dots(ax, shift[q], labels[1:], t)
        ax.set_xlim(left=0)
        if k == 0:
            ax.set_yticklabels(labels[1:], fontsize=6.6)
        else:
            ax.tick_params(labelleft=False)
        fs.panel_label(ax, "abcd"[k])
    fig.text(0.5, -0.13, "Mean absolute change from full DIGEST across candidate foods", ha="center",
             fontsize=7, color=fs.INK2)
    fs.save(fig, out, "prediction_shift_by_ablation")
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.9), sharey=True, gridspec_kw={"wspace": 0.3})
    for k, (ax, q, t) in enumerate(zip(axes, ("shift_gi", "shift_mh", "shift_burden", "changed"), titles)):
        bars(ax, shift[q], labels[1:], t)
        ax.set_xlim(left=0)
        if k == 0:
            ax.set_yticklabels(labels[1:], fontsize=6.6)
        else:
            ax.tick_params(labelleft=False)
        fs.panel_label(ax, "abcd"[k])
    fig.text(0.5, -0.13, "Mean absolute change from full DIGEST across candidate foods", ha="center",
             fontsize=7, color=fs.INK2)
    fs.save(fig, out, "prediction_shift_by_ablation_bars")

    with open(tables / "pruned_ablations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{'variant':22s} " + " ".join(f"{m:>8s}" for m in METRICS))
    for i, k in enumerate(keys):
        print(f"{k:22s} " + " ".join(f"{absolute[m][i][0]:8.4f}" for m in METRICS))
    for i, k in enumerate(keys[1:]):
        print(f"shift {k:20s} " + " ".join(f"{shift[q][i][0]:6.2f}" for q in shift))


if __name__ == "__main__":
    main()
