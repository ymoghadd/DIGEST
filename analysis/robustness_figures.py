"""Robustness figures: coverage by food x severity, rare profiles, uncertainty.

Usage: python -P -E robustness_figures.py RECORDS_NPZ OUT_DIR
RECORDS_NPZ comes from robustness_compute.py. Writes PDF/PNG figures and a CSV
for every plotted quantity. Intervals are 95% percentile bootstraps over the
15 seed clusters, as in the paper.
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
from matplotlib.colors import TwoSlopeNorm

SEV_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0001)
SEV_LABELS = ("Minimal\n<0.25", "Mild\n0.25–0.5", "Moderate\n0.5–0.75", "Severe\n≥0.75")
MIN_CELL = 20
ALL = fs.METHODS + (fs.REFERENCE,)




def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def binned(r, key_bins, methods, metric):
    rows = []
    for b in np.unique(key_bins):
        mask = key_bins == b
        for meth in methods:
            mean, lo, hi = fs.cluster_boot(r[f"{meth}_{metric}"][mask], r["seed"][mask])
            rows.append({"bin": int(b), "method": meth, "metric": metric, "n": int(mask.sum()),
                         "mean": mean, "lo": lo, "hi": hi})
    return rows


def dot_panel(ax, rows, methods, xlabels, ylabel, pct=False):
    nb, nm = len(xlabels), len(methods)
    width = 0.72
    for k, meth in enumerate(methods):
        sub = [x for x in rows if x["method"] == meth]
        xs = np.arange(nb) - width / 2 + width * (k + 0.5) / nm
        scale = 100 if pct else 1
        mean = np.array([x["mean"] for x in sub]) * scale
        lo = np.array([x["lo"] for x in sub]) * scale
        hi = np.array([x["hi"] for x in sub]) * scale
        ref = meth == fs.REFERENCE
        ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt=fs.MARKERS[meth],
                    color=fs.COLORS[meth], mfc="white" if ref else fs.COLORS[meth],
                    ms=4, lw=1, capsize=0, label=fs.LABELS[meth], zorder=3 if meth == "gbdt" else 2)
    ax.set_xticks(np.arange(nb))
    ax.set_xticklabels(xlabels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def sev_bin(x):
    return np.digitize(x, SEV_EDGES[1:-1])


def quintile(x):
    return np.digitize(x, np.quantile(x, [0.2, 0.4, 0.6, 0.8]))


def fig_food_severity(r, names, out, tables):
    best = r["oracle_best"]
    order = np.argsort(-np.bincount(best, minlength=36))
    counts = np.bincount(best, minlength=36)
    gi_b, mh_b = sev_bin(r["gi"]), sev_bin(r["mh"])
    keep = [f for f in order if max(((best == f) & (gi_b == b)).sum() for b in range(4)) >= MIN_CELL
            or max(((best == f) & (mh_b == b)).sum() for b in range(4)) >= MIN_CELL]
    dropped = [f for f in order if f not in keep and counts[f] > 0]
    order = np.array(keep)
    panels = [("gi", "DIGEST top-1 recall by GI severity", "gbdt", None),
              ("mh", "DIGEST top-1 recall by MH severity", "gbdt", None),
              ("gi", "DIGEST minus Causal Transformer, by GI severity", "gbdt", "causal_transformer")]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 6.6), gridspec_kw={"wspace": 0.08})
    rows = []
    for p, (state, title, meth, ref) in enumerate(panels):
        ax = axes[p]
        bins = sev_bin(r[state])
        mat = np.full((len(order), 4), np.nan)
        cnt = np.zeros((len(order), 4), int)
        for i, food in enumerate(order):
            for b in range(4):
                mask = (best == food) & (bins == b)
                cnt[i, b] = mask.sum()
                if cnt[i, b] >= MIN_CELL:
                    v = r[f"{meth}_top1"][mask].mean()
                    if ref:
                        v -= r[f"{ref}_top1"][mask].mean()
                    mat[i, b] = v
                rows.append({"panel": title, "food": names[food], "severity_bin": b,
                             "n": int(cnt[i, b]), "value": mat[i, b]})
        if ref:
            im = ax.imshow(mat, cmap=fs.DIV.reversed(), norm=TwoSlopeNorm(0, -0.6, 0.6), aspect="auto")
        else:
            im = ax.imshow(mat, cmap=fs.SEQ, vmin=0, vmax=1, aspect="auto")
        ax.set_facecolor("#f4f4f2")
        for i in range(len(order)):
            for b in range(4):
                if np.isfinite(mat[i, b]):
                    v = mat[i, b]
                    light = (abs(v) > 0.4) if ref else (v > 0.55)
                    ax.text(b, i, f"{v:+.2f}" if ref else f"{v:.2f}", ha="center", va="center",
                            fontsize=5.2, color="white" if light else fs.INK2)
        ax.set_xticks(range(4))
        ax.set_xticklabels([s.split("\n")[0] for s in SEV_LABELS], rotation=0, fontsize=6.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f"{fs.short_name(names[f])}  ({np.bincount(best, minlength=36)[f]})" for f in order]
                           if p == 0 else [], fontsize=6)
        ax.grid(False)
        ax.set_title(title, fontsize=7.5, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.025, pad=0.04)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("Recall difference" if ref else "Recall", fontsize=6.5)
        fs.panel_label(ax, "abc"[p])
    fig.text(0.0, 0.02, f"Rows: oracle-best food (test decisions where it is best). Gray: fewer than "
             f"{MIN_CELL} decisions. Omitted (always <{MIN_CELL} per cell): "
             + ", ".join(f"{fs.short_name(names[f])} ({counts[f]})" for f in dropped) + ". "
             "In (c), blue means DIGEST finds the food more often.", fontsize=6, color=fs.INK2, wrap=True)
    fs.save(fig, out, "coverage_food_by_severity")
    write_csv(tables / "coverage_food_by_severity.csv", rows)


def fig_severity_methods(r, out, tables):
    bins = sev_bin(0.5 * (r["gi"] + r["mh"]))
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5))
    rows = []
    for ax, metric, ylab, pct in ((axes[0], "top1", "Top-1 agreement (%)", True),
                                   (axes[1], "regret", "Expected regret", False)):
        rr = binned(r, bins, ALL, metric)
        rows += rr
        dot_panel(ax, rr, ALL, [f"{s}\n(n={int((bins == b).sum()):,})" for b, s in enumerate(SEV_LABELS)],
                  ylab, pct)
        ax.set_xlabel("Current symptom burden, ½(GI + MH)")
    fs.panel_label(axes[0], "a"); fs.panel_label(axes[1], "b")
    axes[0].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.32), fontsize=6.5)
    fs.save(fig, out, "performance_by_severity")
    write_csv(tables / "performance_by_severity.csv", rows)


def fig_rarity(r, out, tables):
    q = quintile(r["rarity"])
    edges = np.quantile(r["rarity"], [0, 0.2, 0.4, 0.6, 0.8, 1])
    labels = [f"Q{k + 1}\n{edges[k]:.2f}–{edges[k + 1]:.2f}" for k in range(5)]
    labels[0] = "Q1 typical\n" + labels[0].split("\n")[1]
    labels[4] = "Q5 rarest\n" + labels[4].split("\n")[1]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5))
    rows = []
    for ax, metric, ylab, pct in ((axes[0], "top1", "Top-1 agreement (%)", True),
                                   (axes[1], "regret", "Expected regret", False)):
        rr = binned(r, q, ALL, metric)
        rows += rr
        dot_panel(ax, rr, ALL, labels, ylab, pct)
        ax.set_xlabel("Profile rarity quintile")
    fs.panel_label(axes[0], "a"); fs.panel_label(axes[1], "b")
    axes[0].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.32), fontsize=6.5)
    fs.save(fig, out, "performance_by_profile_rarity")
    write_csv(tables / "performance_by_profile_rarity.csv", rows)


def fig_uncertainty(r, out, tables):
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.45), gridspec_kw={"wspace": 0.38})
    rows = []
    # (a) top-1 by each model's own decision confidence (predicted top-2 margin).
    ax = axes[0]
    for meth in ALL:
        q = quintile(r[f"{meth}_margin"])
        vals = [fs.cluster_boot(r[f"{meth}_top1"][q == b], r["seed"][q == b]) for b in range(5)]
        mean = np.array([v[0] for v in vals]) * 100
        lo = np.array([v[1] for v in vals]) * 100
        hi = np.array([v[2] for v in vals]) * 100
        ref = meth == fs.REFERENCE
        ax.plot(range(1, 6), mean, marker=fs.MARKERS[meth], color=fs.COLORS[meth],
                mfc="white" if ref else fs.COLORS[meth], lw=1.3, ls="--" if ref else "-",
                label=fs.LABELS[meth], zorder=3 if meth == "gbdt" else 2)
        if meth == "gbdt":
            ax.fill_between(range(1, 6), lo, hi, color=fs.COLORS[meth], alpha=0.15, lw=0)
        rows += [{"panel": "top1_by_confidence", "method": meth, "quintile": b + 1,
                  "mean": v[0], "lo": v[1], "hi": v[2]} for b, v in enumerate(vals)]
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Q1\nleast", "Q2", "Q3", "Q4", "Q5\nmost"])
    ax.set_xlabel("Model confidence quintile\n(predicted best-to-second margin)")
    ax.set_ylabel("Top-1 agreement (%)")
    fs.panel_label(ax, "a")
    # (b) risk-coverage: regret among the most confident fraction of decisions.
    ax = axes[1]
    fractions = np.linspace(0.1, 1.0, 19)
    for meth in ALL:
        order = np.argsort(-r[f"{meth}_margin"])
        reg = r[f"{meth}_regret"][order]
        curve = [reg[: max(1, int(round(f * len(reg))))].mean() for f in fractions]
        ref = meth == fs.REFERENCE
        ax.plot(fractions * 100, curve, color=fs.COLORS[meth], lw=1.3, ls="--" if ref else "-",
                marker=fs.MARKERS[meth], markevery=[len(fractions) - 1], mfc="white" if ref else fs.COLORS[meth])
        rows += [{"panel": "risk_coverage", "method": meth, "coverage": float(f), "mean": float(c),
                  "lo": "", "hi": ""} for f, c in zip(fractions, curve)]
    ax.set_xlabel("Coverage: share of decisions answered (%)\n(most confident first)")
    ax.set_ylabel("Mean regret of answered decisions")
    fs.panel_label(ax, "b")
    # (c) DIGEST: regret by the online-ridge leverage of its recommended food.
    ax = axes[2]
    q = quintile(r["lev_choice"])
    for meth, metric in (("gbdt", "regret"),):
        vals = [fs.cluster_boot(r[f"{meth}_{metric}"][q == b], r["seed"][q == b]) for b in range(5)]
    mean = np.array([v[0] for v in vals]); lo = np.array([v[1] for v in vals]); hi = np.array([v[2] for v in vals])
    ax.errorbar(range(1, 6), mean, yerr=[mean - lo, hi - mean], fmt="o-", color=fs.COLORS["gbdt"],
                lw=1.3, ms=4, capsize=0)
    rows += [{"panel": "gbdt_regret_by_leverage", "method": "gbdt", "quintile": b + 1,
              "mean": v[0], "lo": v[1], "hi": v[2]} for b, v in enumerate(vals)]
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Q1\nlow", "Q2", "Q3", "Q4", "Q5\nhigh"])
    ax.set_xlabel("Patient-layer uncertainty quintile\n(leverage of recommended food)")
    ax.set_ylabel("DIGEST expected regret")
    fs.panel_label(ax, "c")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=6.5)
    fs.save(fig, out, "performance_by_uncertainty")
    write_csv(tables / "performance_by_uncertainty.csv",
              [{k: row.get(k, "") for k in ("panel", "method", "quintile", "coverage", "mean", "lo", "hi")}
               for row in rows])


def fig_conformal(r, names, out, tables):
    scale = np.sqrt(1 + r["lev_logged"])
    cov = {"GI": (np.abs(r["y_gi"] - r["p_gi"]) <= r["q_gi"]).astype(float),
           "MH": (np.abs(r["y_mh"] - r["p_mh"]) <= r["q_mh"]).astype(float)}
    covn = {"GI": (np.abs(r["y_gi"] - r["p_gi"]) <= r["qn_gi"] * scale).astype(float),
            "MH": (np.abs(r["y_mh"] - r["p_mh"]) <= r["qn_mh"] * scale).astype(float)}
    groupings = [
        ("Next-step severity of the head", None),
        ("Patient-response scenario", r["scenario"].astype(int)),
        ("Patient-layer uncertainty quintile\n(leverage of logged food)", quintile(r["lev_logged"])),
        ("Decisions of history", np.minimum(r["t"] // 6, 4)),
    ]
    ticks = [["<0.25", "0.25–\n0.5", "0.5–\n0.75", "≥0.75"], ["No\nPredictive", "Weak", "Moderate"],
             ["Q1\nlow", "Q2", "Q3", "Q4", "Q5\nhigh"], ["0–5", "6–11", "12–17", "18–23", "24–28"]]
    if fs.NARROW:
        fig, axes = plt.subplots(2, 2, figsize=(fs.W, 4.4), sharey=True, gridspec_kw={"wspace": 0.12, "hspace": 0.75})
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.3), sharey=True, gridspec_kw={"wspace": 0.12})
    rows = []
    for k, (ax, (xlabel, grp)) in enumerate(zip(axes, groupings)):
        series = [("GI", "standard", cov, "#2a78d6", "o", "--", "white"),
                  ("MH", "standard", cov, "#eb6834", "s", "--", "white"),
                  ("GI", "leverage-scaled", covn, "#2a78d6", "o", "-", None),
                  ("MH", "leverage-scaled", covn, "#eb6834", "s", "-", None)]
        for h, (head, kind, cv, color, mk, ls, mfc) in enumerate(series):
            g = sev_bin(r["y_gi" if head == "GI" else "y_mh"]) if grp is None else grp
            nb = len(ticks[k])
            vals = [fs.cluster_boot(cv[head][g == b], r["seed"][g == b]) for b in range(nb)]
            mean = np.array([v[0] for v in vals]) * 100
            lo = np.array([v[1] for v in vals]) * 100
            hi = np.array([v[2] for v in vals]) * 100
            xs = np.arange(nb) + (h - 1.5) * 0.11
            ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt=mk, ls=ls, color=color, ms=3.4,
                        mfc=mfc or color, lw=1.1, capsize=0, label=f"{head}, {kind}")
            rows += [{"grouping": xlabel.replace("\n", " "), "head": head, "interval": kind, "bin": b,
                      "n": int((g == b).sum()), "coverage": v[0], "lo": v[1], "hi": v[2]}
                     for b, v in enumerate(vals)]
        ax.axhline(90, color=fs.INK2, lw=0.8, ls=":", zorder=1)
        ax.set_xticks(range(len(ticks[k]))); ax.set_xticklabels(ticks[k], fontsize=6.3)
        ax.set_xlabel(xlabel, fontsize=7)
        ax.grid(axis="x", visible=False)
        fs.panel_label(ax, "abcd"[k])
    axes[0].set_ylabel("Empirical coverage of 90%\nconformal interval (%)")
    if fs.NARROW:
        axes[2].set_ylabel("Empirical coverage of 90%\nconformal interval (%)")
    axes[1].text(2, 77.2, "dotted line: 90% target", fontsize=6, color=fs.INK2, ha="center", va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2 if fs.NARROW else 4, loc="upper center",
               bbox_to_anchor=(0.5, 1.06 if fs.NARROW else 1.1), fontsize=6.8 if fs.NARROW else 6.5)
    fs.save(fig, out, "conformal_coverage_by_group")
    write_csv(tables / "conformal_coverage_by_group.csv", rows)

    # Food x severity coverage heatmap (logged food, GI head and MH head).
    order = np.arange(36)
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 7.2), gridspec_kw={"wspace": 0.06})
    rows = []
    norm = TwoSlopeNorm(90, 70, 100)
    for p, head in enumerate(("GI", "MH")):
        ax = axes[p]
        g = sev_bin(r["y_gi" if head == "GI" else "y_mh"])
        mat = np.full((36, 4), np.nan)
        for food in order:
            for b in range(4):
                mask = (r["logged"] == food) & (g == b)
                if mask.sum() >= MIN_CELL:
                    mat[food, b] = cov[head][mask].mean() * 100
                rows.append({"head": head, "food": names[food], "severity_bin": b,
                             "n": int(mask.sum()), "coverage": mat[food, b]})
        im = ax.imshow(mat, cmap=fs.DIV.reversed(), norm=norm, aspect="auto")
        ax.set_facecolor("#f4f4f2")
        for i in range(36):
            for b in range(4):
                if np.isfinite(mat[i, b]):
                    ax.text(b, i, f"{mat[i, b]:.0f}", ha="center", va="center", fontsize=5.2,
                            color="white" if (mat[i, b] < 76 or mat[i, b] > 96) else fs.INK2)
        ax.set_xticks(range(4)); ax.set_xticklabels(["<0.25", "0.25–0.5", "0.5–0.75", "≥0.75"], fontsize=6)
        ax.set_yticks(range(36)); ax.set_yticklabels([fs.short_name(names[f]) for f in order] if p == 0 else [], fontsize=6)
        ax.set_title(f"{head} head: coverage (%) by next-step {head} severity", fontsize=7, loc="left")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        fs.panel_label(ax, "ab"[p])
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.025, pad=0.04)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    cb.set_label("Empirical coverage (%); target 90", fontsize=6.5)
    fs.save(fig, out, "conformal_coverage_food_by_severity")
    write_csv(tables / "conformal_coverage_food_by_severity.csv", rows)


def fig_history(r, out, tables):
    bins = np.minimum(r["t"] // 3, 9)
    labels = [f"{3 * b}–{3 * b + 2}" for b in range(9)] + ["27–28"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.W, 2.7 if fs.NARROW else 2.4),
                             gridspec_kw={"wspace": 0.38 if fs.NARROW else 0.2})
    rows = []
    for ax, metric, ylab, pct in ((axes[0], "top1", "Top-1 agreement (%)", True),
                                   (axes[1], "regret", "Expected regret", False)):
        for meth in ALL:
            vals = [fs.cluster_boot(r[f"{meth}_{metric}"][bins == b], r["seed"][bins == b]) for b in range(10)]
            s = 100 if pct else 1
            mean = np.array([v[0] for v in vals]) * s
            lo = np.array([v[1] for v in vals]) * s
            hi = np.array([v[2] for v in vals]) * s
            ref = meth == fs.REFERENCE
            ax.plot(range(10), mean, color=fs.COLORS[meth], marker=fs.MARKERS[meth], ms=3.2,
                    mfc="white" if ref else fs.COLORS[meth], lw=1.3, ls="--" if ref else "-",
                    label=fs.LABELS[meth], zorder=3 if meth == "gbdt" else 2)
            if meth in ("gbdt", fs.REFERENCE):
                ax.fill_between(range(10), lo, hi, color=fs.COLORS[meth], alpha=0.13, lw=0)
            rows += [{"metric": metric, "method": meth, "decisions_bin": labels[b], "mean": v[0],
                      "lo": v[1], "hi": v[2]} for b, v in enumerate(vals)]
        ax.set_xticks(range(10))
        ax.set_xticklabels(labels, fontsize=6.3, rotation=45 if fs.NARROW else 0, ha="right" if fs.NARROW else "center")
        ax.set_xlabel("Decision index t" if fs.NARROW else "Decision index t (decisions of factual history)")
        ax.set_ylabel(ylab)
    fs.panel_label(axes[0], "a"); fs.panel_label(axes[1], "b")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, ncol=3 if fs.NARROW else 6, loc="upper center",
               bbox_to_anchor=(0.5, 1.13 if fs.NARROW else 1.07), fontsize=6.8 if fs.NARROW else 6.5)
    fs.save(fig, out, "performance_by_history_length")
    write_csv(tables / "performance_by_history_length.csv", rows)


def main():
    rec, out = Path(sys.argv[1]), Path(sys.argv[2])
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    r = dict(np.load(rec))
    names = [str(n) for n in r.pop("food_names")]
    fig_food_severity(r, names, out, tables)
    fig_severity_methods(r, out, tables)
    if len(np.unique(np.quantile(r["rarity"], [0.2, 0.4, 0.6, 0.8]))) == 4:
        fig_rarity(r, out, tables)
    else:
        print("profile rarity is degenerate (test profiles repeat in training); rarity figure skipped")
    fig_uncertainty(r, out, tables)
    fig_conformal(r, names, out, tables)
    fig_history(r, out, tables)


if __name__ == "__main__":
    main()
