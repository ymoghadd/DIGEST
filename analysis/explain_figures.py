"""Explanation figures: exact Shapley attributions for DIGEST and the LIME comparison.

Usage: python -P -E explain_figures.py EXPLAIN_NPZ EXPLAIN_JSON REPO_ROOT DATASET_DIR OUT_DIR
"""

import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fs = _load("figstyle", HERE / "figstyle.py")
ec = _load("explain_compute", HERE / "explain_compute.py")
import matplotlib.pyplot as plt

LABELS = ("Fat", "Protein", "Carbohydrate", "Fiber", "Sugars", "Vitamin C", "Cholesterol", "Niacin",
          "Riboflavin", "Excess fructose", "Fructan", "GOS", "Lactose", "Sorbitol", "Mannitol",
          "Polyols (unsplit)")
POP, PAT = fs.COLORS["gbdt"], fs.COLORS["doflow"]
LIME_VARIANTS = (("default", "LIME, default\n(discretized)"), ("continuous", "LIME,\ncontinuous"),
                 ("continuous_local", "LIME, continuous,\nsampled at instance"))


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def fig_global(r, out, tables):
    seeds = r["seed"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.W, 3.4), gridspec_kw={"wspace": 0.75})
    rows = []
    for h, (ax, head) in enumerate(zip(axes, ("GI", "MH"))):
        pop = np.abs(r["pop_choice"][:, :, h]); pat = np.abs(r["pat_choice"][:, :, h])
        mp = pop.mean(0); mt = pat.mean(0)
        order = np.argsort(mp + mt)
        ax.barh(range(16), mp[order], color=POP, height=0.68, lw=0, label="Population model")
        ax.barh(range(16), mt[order], left=mp[order], color=PAT, height=0.68, lw=0, label="Patient layer")
        ax.set_yticks(range(16)); ax.set_yticklabels([LABELS[k] for k in order], fontsize=6.6)
        ax.set_xlabel(f"Mean |Shapley value| on the {head} logit")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{head} head" if fs.NARROW else f"{head} head: recommended food vs menu average",
                     fontsize=7.4, loc="left", pad=6)
        fs.panel_label(ax, "ab"[h])
        for k in range(16):
            ci = fs.cluster_boot(pop[:, k] + pat[:, k], seeds)
            rows.append({"head": head, "descriptor": LABELS[k], "population": mp[k], "patient": mt[k],
                         "total": ci[0], "total_lo": ci[1], "total_hi": ci[2],
                         "patient_share": mt[k] / (mp[k] + mt[k])})
    if fs.NARROW:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=7)
    else:
        axes[0].legend(loc="lower right", fontsize=6.5)
    fs.save(fig, out, "explain_global_importance")
    write_csv(tables / "explain_global_importance.csv", rows)


def fig_contrastive(case, foods_names, out, tables):
    decisions = case["decisions"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.W, 3.5), gridspec_kw={"wspace": 0.85})
    rows = []
    for ax, t, letter in zip(axes, (0, 28), "ab"):
        d = decisions[str(t)]
        dB = np.array(d["dburden"]) * 100
        order = np.argsort(np.abs(dB))[-10:]
        colors = [fs.COLORS["gbdt"] if v < 0 else fs.COLORS["doflow"] for v in dB[order]]
        ax.barh(range(len(order)), dB[order], color=colors, height=0.66, lw=0)
        ax.axvline(0, color=fs.INK2, lw=0.8)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([LABELS[k] for k in order], fontsize=6.6)
        a, b = fs.short_name(foods_names[d["choice"]]), fs.short_name(foods_names[d["runner"]])
        total = (d["burden"][0] - d["burden"][1]) * 100
        ax.set_title(f"Decision t = {t}: {a} over {b}\npredicted burden {total:+.2f} points (all 16 descriptors)",
                     fontsize=7, loc="left", pad=7)
        ax.set_xlabel("Contribution to burden difference (points)\nblue favors the recommended food")
        ax.grid(axis="y", visible=False)
        fs.panel_label(ax, letter)
        rows += [{"t": t, "recommended": a, "runner_up": b, "descriptor": LABELS[k], "contribution_points": dB[k]}
                 for k in range(16)]
    fs.save(fig, out, "explain_contrastive_case")
    write_csv(tables / "explain_contrastive_case.csv", rows)


def fig_history(r, out, tables):
    seeds, t = r["seed"], r["t"]
    bins = np.minimum(t // 3, 9)
    labels = [f"{3 * b}-{3 * b + 2}" for b in range(9)] + ["27-28"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.W, 2.4), gridspec_kw={"wspace": 0.35})
    rows = []
    ax = axes[0]
    for h, (head, color, mk) in enumerate((("GI", POP, "o"), ("MH", PAT, "s"))):
        pat = np.abs(r["pat_choice"][:, :, h]).sum(1); pop = np.abs(r["pop_choice"][:, :, h]).sum(1)
        share = pat / (pat + pop)
        vals = [fs.cluster_boot(share[bins == b], seeds[bins == b]) for b in range(10)]
        mean = np.array([v[0] for v in vals]) * 100
        ax.plot(range(10), mean, marker=mk, ms=3.2, color=color, lw=1.4, label=f"{head} head")
        ax.fill_between(range(10), [v[1] * 100 for v in vals], [v[2] * 100 for v in vals], color=color, alpha=0.15, lw=0)
        rows += [{"panel": "patient_share", "head": head, "decisions": labels[b], "mean": v[0], "lo": v[1], "hi": v[2]}
                 for b, v in enumerate(vals)]
    ax.set_xticks(range(10)); ax.set_xticklabels(labels, fontsize=6)
    ax.set_xlabel("Decision index t"); ax.set_ylabel("Patient layer share of\nattribution (%)")
    ax.legend(fontsize=6.5)
    fs.panel_label(ax, "a")
    ax = axes[1]
    fodmap = np.zeros(len(t), bool)
    top = np.abs(r["dburden"]).argmax(1)
    fodmap = top >= 9
    vals = [fs.cluster_boot(fodmap[bins == b].astype(float), seeds[bins == b]) for b in range(10)]
    ax.plot(range(10), [v[0] * 100 for v in vals], marker="o", ms=3.2, color=fs.COLORS["g_transformer"], lw=1.4)
    ax.fill_between(range(10), [v[1] * 100 for v in vals], [v[2] * 100 for v in vals], color=fs.COLORS["g_transformer"],
                    alpha=0.15, lw=0)
    ax.set_xticks(range(10)); ax.set_xticklabels(labels, fontsize=6)
    ax.set_xlabel("Decision index t"); ax.set_ylabel("Decisions whose top reason\nis a FODMAP component (%)")
    rows += [{"panel": "fodmap_top_driver", "head": "burden", "decisions": labels[b], "mean": v[0], "lo": v[1], "hi": v[2]}
             for b, v in enumerate(vals)]
    fs.panel_label(ax, "b")
    fs.save(fig, out, "explain_over_history")
    write_csv(tables / "explain_over_history.csv", rows)


def lime_metrics(j):
    out = {}
    for v, _ in LIME_VARIANTS:
        R = {k: [] for k in ("spearman", "top3", "sign", "stability")}
        for row in (x for x in j["lime"] if x["variant"] == v):
            ex = np.array(row["exact"]); runs = np.array(row["runs"]); mean = runs.mean(0)
            big = np.abs(ex) > 0.05 * np.abs(ex).max()
            R["spearman"].append(spearmanr(np.abs(mean), np.abs(ex)).correlation)
            R["top3"].append(len(set(np.argsort(-np.abs(mean))[:3]) & set(np.argsort(-np.abs(ex))[:3])) / 3)
            R["sign"].append((np.sign(mean) == np.sign(ex))[big].mean())
            tops = [frozenset(np.argsort(-np.abs(x))[:3]) for x in runs]
            R["stability"].append(np.mean([a == tops[0] for a in tops[1:]]))
        out[v] = {k: (float(np.nanmean(x)), float(np.nanstd(x) / np.sqrt(len(x)))) for k, x in R.items()}
        out[v]["seconds"] = float(np.mean([x["seconds_per_run"] for x in j["lime"] if x["variant"] == v]))
    return out


def fig_lime(j, closed_seconds, out, tables):
    M = lime_metrics(j)
    fig, axes = plt.subplots(1, 3, figsize=(fs.W, 2.6), gridspec_kw={"wspace": 0.5, "width_ratios": [1.5, 1.2, 1]})
    ax = axes[0]
    metrics = (("spearman", "Rank\ncorr."), ("top3", "Top-3\noverlap"),
               ("sign", "Sign\nagree."), ("stability", "Stable\ntop-3"))
    colors = ("#86b6ef", "#3987e5", "#184f95")
    width = 0.26
    for k, (v, lab) in enumerate(LIME_VARIANTS):
        xs = np.arange(len(metrics)) + (k - 1) * width
        vals = [M[v][m][0] for m, _ in metrics]; errs = [1.96 * M[v][m][1] for m, _ in metrics]
        ax.bar(xs, vals, width=width * 0.92, color=colors[k], lw=0, label=lab.replace("\n", " "),
               yerr=errs, error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": fs.INK2})
    ax.axhline(1.0, color=fs.INK, lw=0.8, ls=":")
    ax.text(len(metrics) - 0.5, 1.02, "exact Shapley = 1 (deterministic)", fontsize=5.8, ha="right", color=fs.INK2)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels([m[1] for m in metrics], fontsize=6)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Agreement with exact Shapley\n(mean over 60 explanations)")
    ax.legend(fontsize=5.6, loc="upper left", bbox_to_anchor=(0, 1.32), ncol=1)
    ax.grid(axis="x", visible=False)
    fs.panel_label(ax, "a")
    # (b) one case: exact vs the 10 LIME runs (continuous) per descriptor.
    ax = axes[1]
    row = next(x for x in j["lime"] if x["variant"] == "continuous" and x["case"] == 0)
    ex = np.array(row["exact"]); runs = np.array(row["runs"])
    order = np.argsort(np.abs(ex))[-8:]
    for y, k in enumerate(order):
        ax.plot(runs[:, k], np.full(len(runs), y), "o", ms=2.6, color=fs.COLORS["doflow"], alpha=0.6,
                label="LIME runs" if y == 0 else None)
        ax.plot(ex[k], y, "D", ms=4.2, color=fs.COLORS["gbdt"], label="Exact Shapley" if y == 0 else None)
    ax.axvline(0, color=fs.INK2, lw=0.7)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LABELS[k] for k in order], fontsize=6)
    ax.set_xlabel("Attribution on the GI logit")
    ax.legend(fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="y", visible=False)
    fs.panel_label(ax, "b")
    # (c) compute time per explanation (log scale).
    ax = axes[2]
    ver = j["verification"]
    times = [("Closed form\n(all 36 foods)", closed_seconds),
             ("LIME (one food,\n5000 samples)", M["continuous"]["seconds"]),
             ("Brute force\n2^16 subsets", float(np.mean([v["seconds_bruteforce"] for v in ver]))),
             ("shap Exact\n(library)", float(np.mean([v["seconds_shap_library"] for v in ver])))]
    ax.barh(range(4)[::-1], [t for _, t in times], color=[fs.COLORS["gbdt"], fs.COLORS["doflow"], fs.MUTED, fs.MUTED],
            height=0.6, lw=0)
    ax.set_xscale("log")
    ax.set_yticks(range(4)[::-1]); ax.set_yticklabels([n for n, _ in times], fontsize=5.8)
    for y, (_, tval) in zip(range(4)[::-1], times):
        ax.text(tval * 1.3, y, f"{tval:.1e} s" if tval < 0.01 else f"{tval:.2f} s", va="center", fontsize=5.8,
                color=fs.INK2)
    ax.set_xlabel("Seconds per explanation")
    ax.set_xlim(right=max(t for _, t in times) * 40)
    ax.grid(axis="y", visible=False)
    fs.panel_label(ax, "c")
    fs.save(fig, out, "explain_lime_vs_exact")
    rows = [{"method": v, **{m: M[v][m][0] for m, _ in metrics}, "seconds": M[v]["seconds"]} for v, _ in LIME_VARIANTS]
    rows.append({"method": "exact_closed_form", "spearman": 1.0, "top3": 1.0, "sign": 1.0, "stability": 1.0,
                 "seconds": closed_seconds})
    write_csv(tables / "explain_lime_vs_exact.csv", rows)
    write_csv(tables / "explain_verification.csv", ver)
    return M


def main():
    npz, js, repo, data, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
    tables = out / "tables"; tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    r = dict(np.load(npz))
    j = json.loads(js.read_text())
    food_names = [str(x) for x in r["food_names"]]
    # Time the closed form on a representative fitted model.
    m = ec.load_model(repo)
    catalog = json.loads((data / "food_catalog.json").read_text())
    foods, _ = m.catalog_features(catalog)
    folder = data / "weak_303101"
    splits = json.loads((folder / "manifest.json").read_text())["splits"]
    with np.load(folder / "observed.npz") as z:
        raw, ctx, act = z["raw"], z["contexts"], z["actions"]
    model = m.fit_population(raw, ctx, act, np.asarray(splits["train"], int), foods, 10.0)
    theta = np.zeros((16, 2))
    t0 = time.perf_counter()
    for _ in range(200):
        ec.exact_shap(model, foods, 0.3, theta)
    closed = (time.perf_counter() - t0) / 200
    fig_global(r, out, tables)
    fig_contrastive(j["case_patient"], food_names, out, tables)
    fig_history(r, out, tables)
    M = fig_lime(j, closed, out, tables)
    print("closed form seconds", closed)
    for v, vals in M.items():
        print(v, {k: (round(x[0], 3) if isinstance(x, tuple) else round(x, 4)) for k, x in vals.items()})


if __name__ == "__main__":
    main()
