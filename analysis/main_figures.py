"""Main-text figures and tables for the DIGEST paper, from per-decision scores.

Usage: python -P -E main_figures.py MAIN_SCORES_NPZ ABLATION_NPZ OUT_DIR

Every interval in the main text comes from one seed-cluster bootstrap: the 15
development seed clusters are resampled with replacement (the three scenarios of a
seed stay together), 10,000 draws, fixed seed. The same draws are used for every
method, so differences are paired. Writes figures (PDF and PNG), main_results.json
with every number quoted in the text, and LaTeX tables in OUT_DIR/tables/.

The seed-605 panel uses the values of the saved seed-605 report (the
raw seed-605 predictions are not part of this repository); see SEED605 below.
"""

import json
import sys
from pathlib import Path
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("figstyle", Path(__file__).with_name("figstyle.py"))
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
import matplotlib.pyplot as plt

B, BOOT_SEED = 10000, 20261106
W_IN = 5.15   # Springer sn-jnl text width (372 pt), so fonts print at their nominal size
SEEDS = np.arange(303101, 303116)
SCEN = ("No Predictive", "Weak", "Moderate")
METHODS = ("digest", "doflow", "g_transformer", "g_net", "causal_transformer")
NAMES = {"digest": "DIGEST", "doflow": "DoFlow", "g_transformer": "G-Transformer", "g_net": "G-Net",
         "causal_transformer": "Causal Transformer", "population_only": "DIGEST, population only"}
COLOR = {"digest": fs.COLORS["gbdt"], **{m: fs.COLORS[m] for m in METHODS[1:]}}
METRICS = (("top1", "Top-1 agreement (%)", 100, "{:.1f}"), ("top3", "Top-3 inclusion (%)", 100, "{:.1f}"),
           ("top5", "Top-5 inclusion (%)", 100, "{:.1f}"), ("regret", "Top-1 expected regret", 1, "{:.4f}"),
           ("sqerr", "Factual probability MSE", 1, "{:.4f}"))
VARIANTS = (("no_personalization", "No personalization"),
            ("no_food_context", "No food $\\times$ context"), ("linear_food", "Linear food terms only"),
            ("no_positive_part", "No positive-part terms"), ("no_squared", "No squared terms"),
            ("no_pairwise", "No pairwise terms"), ("no_fodmap", "No FODMAP features"),
            ("no_drivers", "No baseline drivers"))
TABLE_NAMES = {"no_personalization": "No personalization (population refit)",
               "no_food_context": "No food $\\times$ context terms"}

# Seed-605 post-selection rerun (135 cohorts, 45 seed clusters): values from the saved
# seed-605 report as tabulated in the manuscript; mean, lower, upper.
SEED605 = {
    "digest": {"top1": (35.52, 33.36, 37.74), "top3": (64.59, 61.75, 67.46), "top5": (76.75, 74.24, 79.21),
               "regret": (0.02720, 0.02472, 0.02972), "sqerr": (0.01084, 0.01061, 0.01109)},
    "doflow": {"top1": (20.84, 18.00, 23.87), "top3": (45.83, 41.64, 50.20), "top5": (60.26, 55.87, 64.48),
               "regret": (0.05817, 0.05182, 0.06452), "sqerr": (0.01526, 0.01482, 0.01569)},
    "g_transformer": {"top1": (22.15, 18.81, 25.73), "top3": (46.00, 41.36, 50.76), "top5": (60.22, 55.41, 64.92),
                      "regret": (0.05836, 0.05154, 0.06542), "sqerr": (0.01561, 0.01520, 0.01602)},
    "g_net": {"top1": (20.78, 17.50, 24.22), "top3": (45.24, 40.40, 50.01), "top5": (58.90, 54.08, 63.60),
              "regret": (0.05969, 0.05236, 0.06721), "sqerr": (0.01588, 0.01541, 0.01635)},
    "causal_transformer": {"top1": (21.24, 18.04, 24.66), "top3": (46.22, 41.50, 50.92),
                           "top5": (61.09, 56.53, 65.45), "regret": (0.05710, 0.05035, 0.06400),
                           "sqerr": (0.01659, 0.01618, 0.01702)},
}


class Boot:
    """Seed-cluster bootstrap with shared draws, so all contrasts are paired."""

    def __init__(self, seed_of_row):
        self.idx = np.searchsorted(SEEDS, seed_of_row)
        self.W = np.random.default_rng(BOOT_SEED).multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), B)

    def __call__(self, values, mask=None):
        v = np.asarray(values, float)
        m = np.ones(len(v), bool) if mask is None else mask
        sums = np.bincount(self.idx[m], weights=v[m], minlength=len(SEEDS))
        cnt = np.bincount(self.idx[m], minlength=len(SEEDS)).astype(float)
        boot = (self.W @ sums) / np.maximum(self.W @ cnt, 1)
        return float(v[m].mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def label_after(ax, y, hi, text, span):
    ax.text(hi + 0.025 * span, y, text, va="center", ha="left", fontsize=6.5, color=fs.INK2)


def label_before(ax, y, lo, text, span):
    ax.text(lo - 0.025 * span, y, text, va="center", ha="right", fontsize=6.5, color=fs.INK2)


def hbar_panel(ax, rows, colors, fmt, title, show_labels, zero=True):
    """Horizontal bars with 95% intervals; the value sits past the upper whisker."""
    n = len(rows)
    ys = np.arange(n)[::-1]
    his = [r[3] for r in rows]; los = [r[2] for r in rows]
    left = 0 if zero else min(los)
    span = max(his) - left
    for y, (name, mean, lo, hi), c in zip(ys, rows, colors):
        ax.barh(y, mean, height=0.62, color=c, lw=0, zorder=2)
        ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="none", ecolor=fs.INK, elinewidth=0.8,
                    capsize=2, zorder=3)
        label_after(ax, y, hi, fmt.format(mean), span)
    ax.set_xlim(left, max(his) + 0.30 * span)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows] if show_labels else [], fontsize=7)
    if not show_labels:
        ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=7.6, loc="left")


def dot_panel(ax, rows, colors, fmt, title, show_labels, ref=None, away=False):
    """Points with 95% intervals; the value sits past a whisker.

    With away=True each value sits on the side of its interval away from the
    reference line, so no label crosses that line."""
    n = len(rows)
    ys = np.arange(n)[::-1]
    lo_all, hi_all = min(r[2] for r in rows), max(r[3] for r in rows)
    if ref is not None:
        lo_all, hi_all = min(lo_all, ref), max(hi_all, ref)
    span = hi_all - lo_all
    if ref is not None:
        ax.axvline(ref, color=fs.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for y, (name, mean, lo, hi), c in zip(ys, rows, colors):
        ax.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(mean, y, "o", ms=4.6, color=c, mec="white", mew=0.8, zorder=3)
        if away and ref is not None and hi < ref:
            label_before(ax, y, lo, fmt.format(mean), span)
        else:
            label_after(ax, y, hi, fmt.format(mean), span)
    left_pad = 0.42 if away and any(r[3] < ref for r in rows) else 0.06
    ax.set_xlim(lo_all - left_pad * span, hi_all + 0.42 * span)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows] if show_labels else [], fontsize=7)
    if not show_labels:
        ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=7.6, loc="left")


def five_metric_figure(stats, out, name, note=None):
    """3 x 2 layout: top-1, top-3 / top-5, regret / factual MSE, note."""
    fig, axes = plt.subplots(3, 2, figsize=(W_IN, 4.6), gridspec_kw={"wspace": 0.12, "hspace": 0.62})
    axes[2, 1].set_axis_off()
    for k, (key, title, scale, fmt) in enumerate(METRICS):
        ax = axes.flat[k]
        rows = [(NAMES[m], *[v * scale for v in stats[m][key]]) for m in METHODS]
        hbar_panel(ax, rows, [COLOR[m] for m in METHODS], fmt, title, show_labels=k % 2 == 0)
        fs.panel_label(ax, "abcde"[k])
        if key in ("regret", "sqerr"):
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[2, 1].text(0.02, 0.5, "Bars: pooled means\nLines: 95% seed-cluster\nbootstrap intervals\n"
                    "Higher is better in (a)-(c);\nlower is better in (d), (e)" + (f"\n\n{note}" if note else ""),
                    transform=axes[2, 1].transAxes, fontsize=6.8, color=fs.INK2, va="center")
    fs.save(fig, out, name)


def main():
    scores, abl_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    tables = out / "tables"; tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    z = dict(np.load(scores))
    boot = Boot(z["seed"])
    R = {"bootstrap": f"seed-cluster percentile bootstrap, 15 clusters, {B} draws, seed {BOOT_SEED}"}

    # ---- Development comparison ------------------------------------------------
    dev = {m: {k: boot(z[f"{m}_{k}"]) for k, *_ in METRICS} for m in METHODS + ("population_only",)}
    paired = {m: {k: boot(z[f"digest_{k}"] - z[f"{m}_{k}"]) for k, *_ in METRICS} for m in METHODS[1:]}
    samefit = {k: boot(z[f"digest_{k}"] - z[f"population_only_{k}"]) for k, *_ in METRICS}
    R["dev"], R["dev_paired_digest_minus"], R["samefit_digest_minus_population_only"] = dev, paired, samefit
    five_metric_figure(dev, out, "dev_primary_metrics")

    # ---- By scenario -----------------------------------------------------------
    scen = {m: {k: [boot(z[f"{m}_{k}"], z["scenario"] == s) for s in range(3)] for k in ("top1", "top3")}
            for m in METHODS}
    R["by_scenario"] = scen
    fig, axes = plt.subplots(3, 2, figsize=(W_IN, 4.6), gridspec_kw={"wspace": 0.12, "hspace": 0.62})
    for c, (key, lab) in enumerate((("top1", "Top-1 agreement (%)"), ("top3", "Top-3 inclusion (%)"))):
        for s in range(3):
            ax = axes[s, c]
            rows = [(NAMES[m], *[v * 100 for v in scen[m][key][s]]) for m in METHODS]
            hbar_panel(ax, rows, [COLOR[m] for m in METHODS], "{:.1f}", f"{SCEN[s]}: {lab}", show_labels=c == 0)
            fs.panel_label(ax, "abcdef"[c * 3 + s])
    for c in range(2):
        hi = max(axes[s, c].get_xlim()[1] for s in range(3))
        for s in range(3):
            axes[s, c].set_xlim(0, hi)
    fs.save(fig, out, "dev_by_scenario")

    # ---- Oracle margin -----------------------------------------------------------
    margin = z["oracle_margin"]
    edges = np.quantile(margin, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(edges, margin, side="right") - 1, 0, 9)
    mids = np.array([np.median(margin[bins == b]) for b in range(10)])
    curve = {m: [boot(z[f"{m}_top1"], bins == b) for b in range(10)] for m in METHODS}
    R["margin_bins"] = {"median_margin": mids.tolist(), "n": [int((bins == b).sum()) for b in range(10)],
                        "top1": curve}
    fig, ax = plt.subplots(figsize=(W_IN, 2.9))
    x = np.arange(10)
    for m in METHODS[::-1]:
        mean = np.array([c[0] for c in curve[m]]) * 100
        if m == "digest":
            ax.fill_between(x, [c[1] * 100 for c in curve[m]], [c[2] * 100 for c in curve[m]],
                            color=COLOR[m], alpha=0.15, lw=0)
        ax.plot(x, mean, marker=fs.MARKERS["gbdt" if m == "digest" else m], ms=4.5, color=COLOR[m],
                lw=2.0 if m == "digest" else 1.3, label=NAMES[m], mec="white", mew=0.6,
                zorder=4 if m == "digest" else 3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.4f}" for v in mids], fontsize=6.5, rotation=35, ha="right")
    ax.set_xlabel("Oracle margin between the best and second-best food\n(bin median of equal-count deciles)")
    ax.set_ylabel("Top-1 agreement (%)")
    ax.set_ylim(0, 60)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.24), fontsize=7,
              handlelength=2.2)
    ax.text(0.995, 0.03, "Band: 95% interval for DIGEST", transform=ax.transAxes, ha="right", fontsize=6.3,
            color=fs.INK2)
    fs.save(fig, out, "dev_oracle_margin")

    # ---- Ablations -----------------------------------------------------------------
    if not abl_path.exists():
        print("ablation file missing; skipping ablation figures")
        (out / "main_results.json").write_text(json.dumps(R, indent=1))
        return
    a = dict(np.load(abl_path))
    aboot = Boot(a["seed"])
    keymap = {"top1": "top1", "top3": "top3", "top5": "top5", "regret": "regret", "sqerr": "sqerr"}
    assert np.allclose(np.sort(a["full_regret"]).sum(), np.sort(z["digest_regret"]).sum())
    ab = {v: {k: aboot(a[f"{v}_{keymap[k]}"]) for k, *_ in METRICS} for v, _ in (("full", ""),) + VARIANTS}
    ad = {v: {k: aboot(a[f"{v}_{keymap[k]}"] - a[f"full_{keymap[k]}"]) for k, *_ in METRICS} for v, _ in VARIANTS}
    shift = {v: {k: aboot(a[f"{v}_{k}"]) for k in ("shift_gi", "shift_mh", "shift_burden", "changed")}
             for v, _ in VARIANTS}
    R["ablation"], R["ablation_variant_minus_full"], R["prediction_sensitivity"] = ab, ad, shift
    names = [("full", "DIGEST (full)")] + list(VARIANTS)
    colors = [COLOR["digest"]] + [fs.MUTED] * len(VARIANTS)

    fig, axes = plt.subplots(3, 2, figsize=(W_IN, 6.2), gridspec_kw={"wspace": 0.1, "hspace": 0.5})
    axes[2, 1].set_axis_off()
    for k, (key, title, scale, fmt) in enumerate(METRICS):
        ax = axes.flat[k]
        rows = [(lab, *[x * scale for x in ab[v][key]]) for v, lab in names]
        dot_panel(ax, rows, colors, fmt, title, show_labels=k % 2 == 0, ref=ab["full"][key][0] * scale)
        fs.panel_label(ax, "abcde"[k])
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    axes[2, 1].text(0.02, 0.5, "Points: pooled means\nLines: 95% seed-cluster\nbootstrap intervals\n"
                    "Dashed line: full DIGEST\nEach variant is refitted and\nretuned on validation data",
                    transform=axes[2, 1].transAxes, fontsize=6.8, color=fs.INK2, va="center")
    fs.save(fig, out, "ablation_metrics")

    fig, axes = plt.subplots(3, 2, figsize=(W_IN, 6.2), gridspec_kw={"wspace": 0.1, "hspace": 0.5})
    axes[2, 1].set_axis_off()
    for k, (key, title, scale, fmt) in enumerate(METRICS):
        ax = axes.flat[k]
        good_up = key in ("top1", "top3", "top5")
        rows, cols = [], []
        for v, lab in VARIANTS:
            mean, lo, hi = [x * scale for x in ad[v][key]]
            rows.append((lab, mean, lo, hi))
            worse = (hi < 0) if good_up else (lo > 0)
            better = (lo > 0) if good_up else (hi < 0)
            cols.append(fs.COLORS["doflow"] if worse else fs.COLORS["gbdt"] if better else fs.MUTED)
        if not good_up:   # show regret and MSE differences in units of 1e-3
            rows = [(lab, m_ * 1e3, l_ * 1e3, h_ * 1e3) for lab, m_, l_, h_ in rows]
        short = {"top1": "Top-1 (pp)", "top3": "Top-3 inclusion (pp)", "top5": "Top-5 inclusion (pp)",
                 "regret": "Regret ($\\times10^{-3}$)", "sqerr": "Factual MSE ($\\times10^{-3}$)"}[key]
        dot_panel(ax, rows, cols, "{:+.2f}", short, show_labels=k % 2 == 0, ref=0.0, away=True)
        fs.panel_label(ax, "abcde"[k])
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    axes[2, 1].text(0.02, 0.5, "Paired differences: variant\nminus full DIGEST, with 95%\nseed-cluster intervals\n\n"
                    "Orange: interval shows the\nvariant is worse\nBlue: interval shows the\nvariant is better\n"
                    "Gray: interval includes zero", transform=axes[2, 1].transAxes, fontsize=6.8,
                    color=fs.INK2, va="center")
    fs.save(fig, out, "ablation_paired_differences")

    fig, axes2 = plt.subplots(2, 2, figsize=(W_IN, 4.0), gridspec_kw={"wspace": 0.1, "hspace": 0.45})
    axes = axes2.ravel()
    for k, (key, title, scale, fmt) in enumerate((("shift_gi", "GI probability (pp)", 100, "{:.2f}"),
                                                  ("shift_mh", "MH probability (pp)", 100, "{:.2f}"),
                                                  ("shift_burden", "Burden (pp)", 100, "{:.2f}"),
                                                  ("changed", "Recommendation changed (%)", 100, "{:.1f}"))):
        rows = [(lab, *[x * scale for x in shift[v][key]]) for v, lab in VARIANTS]
        hbar_panel(axes[k], rows, [fs.COLORS["gbdt"]] * len(rows), fmt, title, show_labels=k % 2 == 0)
        fs.panel_label(axes[k], "abcd"[k])
    fig.text(0.5, 0.0, "Mean absolute change from full DIGEST across the 36 candidate foods,\nwith 95% seed-cluster "
             "intervals", ha="center", va="top", fontsize=7, color=fs.INK2)
    fs.save(fig, out, "ablation_prediction_shift")

    # ---- Seed 605 --------------------------------------------------------------------
    s605 = {m: {k: tuple(v / (100 if k.startswith("top") else 1) for v in SEED605[m][k]) for k in SEED605[m]}
            for m in METHODS}
    five_metric_figure(s605, out, "seed605_metrics", note="Seed-605 cohorts:\n45 seed clusters,\n4,050 test patients")

    (out / "main_results.json").write_text(json.dumps(R, indent=1))
    write_tables(R, tables)
    print("wrote figures, tables and main_results.json to", out)


def ci_text(t, scale, fmt, signed=False):
    f = ("{:+" + fmt[2:]) if signed else fmt
    return f"{f.format(t[0] * scale)} [{f.format(t[1] * scale)}, {f.format(t[2] * scale)}]"


def write_tables(R, tables):
    pct, num = "{:.2f}", "{:.4f}"
    rows = []
    for m in METHODS:
        cells = [ci_text(R["dev"][m][k], 100 if k.startswith("top") else 1, pct if k.startswith("top") else num)
                 for k, *_ in METRICS]
        if m == "digest":
            cells = [f"\\textbf{{{c}}}" for c in cells]
            rows.append("\\textbf{DIGEST} & " + " & ".join(cells) + " \\\\")
        else:
            rows.append(f"{NAMES[m]} & " + " & ".join(cells) + " \\\\")
    (tables / "dev_absolute.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for m in METHODS[1:]:
        cells = [ci_text(R["dev_paired_digest_minus"][m][k], 100 if k.startswith("top") else 1,
                         pct if k.startswith("top") else num, signed=True) for k, *_ in METRICS]
        rows.append(f"{NAMES[m]} & " + " & ".join(cells) + " \\\\")
    (tables / "dev_paired.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for v, lab in (("full", "DIGEST (full)"),) + VARIANTS:
        lab = TABLE_NAMES.get(v, lab)
        cells = [(pct if k.startswith("top") else num).format(R["ablation"][v][k][0] * (100 if k.startswith("top") else 1))
                 for k, *_ in METRICS]
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\" + ("\n\\midrule" if v == "full" else ""))
    (tables / "ablation_means.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for k, title, scale, fmt in METRICS:
        rows.append(f"{title} & {ci_text(R['samefit_digest_minus_population_only'][k], scale, pct if scale == 100 else num, True)}")
    (tables / "samefit_dev.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
