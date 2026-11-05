"""Additional explanation figures for the explainability report.

Usage: python -P -E explain_report_figures.py EXPLAIN_NPZ EXPLAIN_JSON REPO_ROOT DATASET_DIR RESULTS_DIR OUT_DIR

Figures: SHAP-style waterfall for one prediction, beeswarm summary, food x descriptor
heatmap of population-model attributions, dependence plots, patient heterogeneity
for fixed foods, and the case patient's explanation timeline. All attributions are
the exact Shapley values from explain_compute.py (menu-average background).
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fs = _load("figstyle", HERE / "figstyle.py")
ec = _load("explain_compute", HERE / "explain_compute.py")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

LABELS = ("Fat", "Protein", "Carbohydrate", "Fiber", "Sugars", "Vitamin C", "Cholesterol", "Niacin",
          "Riboflavin", "Excess fructose", "Fructan", "GOS", "Lactose", "Sorbitol", "Mannitol",
          "Polyols (unsplit)")
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def fig_waterfall(case, names, out, tables, t=28, head=0):
    d = case["decisions"][str(t)]
    contrib = np.array(d["pop_choice"])[:, head] + np.array(d["pat_choice"])[:, head]
    order = np.argsort(np.abs(contrib))[::-1]
    top = order[:10]
    rest = contrib[order[10:]].sum()
    steps = [(LABELS[k], contrib[k], np.array(d["pat_choice"])[k, head]) for k in top] + [("6 other descriptors", rest, 0.0)]
    fig, ax = plt.subplots(figsize=(6.9, 3.6))
    running = 0.0
    rows = []
    for i, (lab, v, pat) in enumerate(steps):
        y = len(steps) - i
        color = fs.COLORS["doflow"] if v > 0 else fs.COLORS["gbdt"]
        ax.barh(y, v, left=running, color=color, height=0.62, lw=0)
        ax.text(running + v + (0.004 if v >= 0 else -0.004), y, f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=6.2, color=fs.INK2)
        if i < len(steps) - 1:
            ax.plot([running + v, running + v], [y - 0.31, y - 0.69], color=fs.AXIS, lw=0.7)
        rows.append({"step": lab, "contribution": v, "patient_part": pat, "cumulative": running + v})
        running += v
    ax.barh(0, running, color=fs.INK2, height=0.62, lw=0)
    ax.text(running + (0.004 if running >= 0 else -0.004), 0, f"{running:+.3f}", va="center",
            ha="left" if running >= 0 else "right", fontsize=6.4, fontweight="bold", color=fs.INK)
    ax.axvline(0, color=fs.INK, lw=0.8)
    cum = np.cumsum([s[1] for s in steps])
    lo, hi = min(0, cum.min(), running), max(0, cum.max(), running)
    pad = 0.12 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_yticks(range(len(steps) + 1)[::-1])
    ax.set_yticklabels([s[0] for s in steps] + ["Total vs menu average"], fontsize=6.8)
    ax.set_xlabel("GI logit relative to the average menu food (red raises predicted GI burden)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Why {fs.short_name(names[d['choice']])} is predicted low in GI burden for the case patient at t = {t}",
                 fontsize=7.4, loc="left")
    fs.save(fig, out, "explain_waterfall")
    write_csv(tables / "explain_waterfall.csv", rows)
    return running


def fig_beeswarm(r, foods, out, tables, head=0, n=5000):
    rng = np.random.default_rng(1)
    idx = rng.choice(len(r["t"]), size=min(n, len(r["t"])), replace=False)
    phi = (r["pop_choice"][idx, :, head] + r["pat_choice"][idx, :, head])
    val = foods[r["choice"][idx]]
    order = np.argsort(np.abs(phi).mean(0))
    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    lim = np.percentile(np.abs(val), 98)
    for y, k in enumerate(order):
        jitter = rng.normal(0, 0.11, len(idx))
        sc = ax.scatter(phi[:, k], y + jitter, c=np.clip(val[:, k], -lim, lim), cmap=fs.DIV,
                        norm=TwoSlopeNorm(0, -lim, lim), s=2.2, lw=0, alpha=0.55, rasterized=True)
    ax.axvline(0, color=fs.INK2, lw=0.8)
    ax.set_yticks(range(16)); ax.set_yticklabels([LABELS[k] for k in order], fontsize=6.6)
    ax.set_xlabel("Shapley value on the GI logit for the recommended food (each dot is one decision)")
    ax.grid(axis="y", visible=False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    cb.set_label("Descriptor value of the food\n(standardized; red = high)", fontsize=6.5)
    cb.solids.set_alpha(1)
    fs.save(fig, out, "explain_beeswarm")
    write_csv(tables / "explain_beeswarm_summary.csv",
              [{"descriptor": LABELS[k], "mean_abs": float(np.abs(phi[:, k]).mean()),
                "share_positive": float((phi[:, k] > 0).mean()), "p05": float(np.percentile(phi[:, k], 5)),
                "p95": float(np.percentile(phi[:, k], 95))} for k in range(16)])


def population_by_food(m, foods, data, results):
    """Population-model attributions for all 36 foods at neutral context, averaged over cohorts."""
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"]
    acc = []
    for scen in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            model = m.fit_population(raw, ctx, act, np.asarray(splits["train"], int), foods,
                                     sel[cohort]["selected"]["population_ridge"])
            pop, _ = ec.exact_shap(model, foods, 0.0, np.zeros((16, 2)))
            acc.append(pop)
    return np.mean(acc, axis=0)  # (36, 16, 2)


def fig_food_heatmap(pop, names, out, tables):
    burden = 0.5 * (pop[:, :, 0] + pop[:, :, 1])
    order = np.argsort(burden.sum(1))
    fig, ax = plt.subplots(figsize=(6.9, 7.0))
    lim = np.percentile(np.abs(burden), 99)
    im = ax.imshow(burden[order], cmap=fs.DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(16)); ax.set_xticklabels(LABELS, rotation=55, ha="right", fontsize=6.4)
    ax.set_yticks(range(36))
    ax.set_yticklabels([f"{fs.short_name(names[j])}  ({burden[j].sum():+.2f})" for j in order], fontsize=6.2)
    ax.axvline(8.5, color=fs.INK2, lw=0.8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    cb.set_label("Average-head logit contribution (red raises burden, blue lowers it)", fontsize=6.5)
    ax.set_title("Population model: each food's reasons, relative to the average menu food (rows sorted by total)",
                 fontsize=7.2, loc="left")
    fs.save(fig, out, "explain_food_heatmap")
    write_csv(tables / "explain_food_heatmap.csv",
              [{"food": names[j], **{LABELS[k]: float(burden[j, k]) for k in range(16)}, "total": float(burden[j].sum())}
               for j in range(36)])
    return burden, order


def fig_dependence(r, foods, out, tables, head=0):
    phi_pop = r["pop_choice"][:, :, head]; phi_pat = r["pat_choice"][:, :, head]
    val = foods[r["choice"]]
    picks = np.argsort(np.abs(phi_pop + phi_pat).mean(0))[::-1][:4]
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.3), sharey=False, gridspec_kw={"wspace": 0.42})
    rng = np.random.default_rng(2)
    idx = rng.choice(len(val), size=min(6000, len(val)), replace=False)
    rows = []
    for ax, k, letter in zip(axes, picks, "abcd"):
        x = val[idx, k] + rng.normal(0, 0.02, len(idx))
        ax.scatter(x, phi_pop[idx, k], s=2.4, lw=0, alpha=0.45, color=fs.COLORS["gbdt"], label="Population", rasterized=True)
        ax.scatter(x, phi_pop[idx, k] + phi_pat[idx, k], s=2.4, lw=0, alpha=0.35, color=fs.COLORS["doflow"],
                   label="Population + patient", rasterized=True)
        ax.axhline(0, color=fs.AXIS, lw=0.7)
        ax.set_xlabel(f"{LABELS[k]} (standardized)", fontsize=6.8)
        if letter == "a":
            ax.set_ylabel("Shapley value (GI logit)")
        fs.panel_label(ax, letter)
        rows.append({"descriptor": LABELS[k], "corr_value_pop": float(np.corrcoef(val[:, k], phi_pop[:, k])[0, 1]),
                     "spread_added_by_patient_layer": float(np.std(phi_pat[:, k]))})
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=4, color=fs.COLORS["gbdt"]),
               plt.Line2D([], [], ls="none", marker="o", ms=4, color=fs.COLORS["doflow"])]
    labels = ["Population", "Population + patient"]
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.1), fontsize=6.5)
    fs.save(fig, out, "explain_dependence")
    write_csv(tables / "explain_dependence.csv", rows)


def final_thetas(m, foods, data, results):
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"]
    thetas, scen_idx = [], []
    for s_idx, scen in enumerate(SCENARIOS):
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            chosen = sel[cohort]["selected"]
            model = m.fit_population(raw, ctx, act, np.asarray(splits["train"], int), foods, chosen["population_ridge"])
            for p in splits["test"]:
                drivers = m._drivers(ctx, int(p))
                F, R = [], []
                for t in range(raw.shape[1] - 1):
                    x = (m.make_design(raw[p, t, -2:], ctx[p, t, 0], drivers, foods) - model["center"]) / model["scale"]
                    a = int(act[p, t + 1])
                    F.append(foods[a]); R.append(m.logit(raw[p, t + 1, -2:]) - x[a] @ model["weights"])
                F, R = np.array(F), np.array(R)
                thetas.append(np.linalg.solve(F.T @ F + chosen["patient_lambda"] * np.eye(16), F.T @ R))
                scen_idx.append(s_idx)
    return np.array(thetas), np.array(scen_idx)


def fig_heterogeneity(thetas, scen, foods, names, out, tables):
    cases = [("2% milk", 12), ("Pear", 13), ("Onion", 10), ("Lentils", 11), ("Pear", 9), ("Peanut butter", 0)]
    idx_of = {fs.short_name(n): j for j, n in enumerate(names)}
    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    rows = []
    rng = np.random.default_rng(3)
    for y, (food, k) in enumerate(cases):
        j = idx_of[food]
        for h, (head, color, off) in enumerate((("GI", fs.COLORS["gbdt"], -0.17), ("MH", fs.COLORS["doflow"], 0.17))):
            v = foods[j, k] * thetas[:, k, h]
            ax.scatter(v, np.full(len(v), y + off) + rng.normal(0, 0.05, len(v)), s=3, lw=0, alpha=0.45, color=color,
                       label=f"{head} head" if y == 0 else None, rasterized=True)
            q = np.percentile(v, [10, 50, 90])
            ax.plot([q[0], q[2]], [y + off, y + off], color=fs.INK, lw=1.0)
            ax.plot(q[1], y + off, "|", color=fs.INK, ms=8, mew=1.4)
            rows.append({"food": food, "descriptor": LABELS[k], "head": head, "p10": q[0], "median": q[1], "p90": q[2],
                         "share_raising_burden": float((v > 0).mean())})
    ax.axvline(0, color=fs.INK2, lw=0.8)
    ax.set_yticks(range(len(cases))); ax.set_yticklabels([f"{f}: {LABELS[k]}" for f, k in cases], fontsize=6.8)
    ax.set_xlabel("Patient-layer Shapley value at the end of each patient's history (675 test patients)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=6.5, loc="lower right")
    for hnd in ax.get_legend().legend_handles:
        hnd.set_alpha(1); hnd.set_sizes([14])
    fs.save(fig, out, "explain_patient_heterogeneity")
    write_csv(tables / "explain_patient_heterogeneity.csv", rows)
    return rows


def fig_timeline(case, names, out, tables):
    ts = sorted(int(t) for t in case["decisions"])
    M = np.array([case["decisions"][str(t)]["dburden"] for t in ts]).T * 100  # (16, T)
    lim = np.percentile(np.abs(M), 98)
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 4.2), gridspec_kw={"height_ratios": [0.5, 3], "hspace": 0.08},
                             sharex=True)
    ax = axes[0]
    rec = [fs.short_name(names[case["decisions"][str(t)]["choice"]]) for t in ts]
    changes = [0] + [i for i in range(1, len(ts)) if rec[i] != rec[i - 1]]
    for i in changes:
        ax.text(ts[i], 0.5, rec[i], rotation=40, fontsize=5.6, ha="left", va="bottom", color=fs.INK2)
        ax.axvline(ts[i], color=fs.AXIS, lw=0.6)
    ax.set_ylim(0, 2.6); ax.set_axis_off()
    ax.set_title("Recommended food (labels where it changes)", fontsize=7, loc="left")
    ax = axes[1]
    im = ax.imshow(M, aspect="auto", cmap=fs.DIV, norm=TwoSlopeNorm(0, -lim, lim),
                   extent=[ts[0] - 0.5, ts[-1] + 0.5, 15.5, -0.5])
    ax.set_yticks(range(16)); ax.set_yticklabels(LABELS, fontsize=6.2)
    ax.set_xlabel("Decision index t")
    ax.grid(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    cb.set_label("Contribution to burden gap vs runner-up\n(points; blue favors the recommendation)", fontsize=6.3)
    fs.save(fig, out, "explain_case_timeline")
    write_csv(tables / "explain_case_timeline.csv",
              [{"t": t, "recommended": rec[i], **{LABELS[k]: float(M[k, i]) for k in range(16)}} for i, t in enumerate(ts)])


def main():
    npz, js, repo, data, results, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), \
        Path(sys.argv[5]), Path(sys.argv[6])
    tables = out / "tables"; tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    r = dict(np.load(npz))
    j = json.loads(js.read_text())
    names = [str(x) for x in r["food_names"]]
    m = ec.load_model(repo)
    foods, _ = m.catalog_features(json.loads((data / "food_catalog.json").read_text()))
    total = fig_waterfall(j["case_patient"], names, out, tables)
    fig_beeswarm(r, foods, out, tables)
    pop = population_by_food(m, foods, data, results)
    burden, order = fig_food_heatmap(pop, names, out, tables)
    fig_dependence(r, foods, out, tables)
    thetas, scen = final_thetas(m, foods, data, results)
    het = fig_heterogeneity(thetas, scen, foods, names, out, tables)
    fig_timeline(j["case_patient"], names, out, tables)
    print("waterfall total", round(total, 4))
    print("lowest-burden foods (population):", [fs.short_name(names[k]) for k in order[:5]])
    print("highest-burden foods (population):", [fs.short_name(names[k]) for k in order[-5:]])
    for row in het:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
