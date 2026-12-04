"""Additional figure types for the DIGEST paper (development cohorts, seeds 303101-303115).

Usage: python -P -E gallery_figures.py DATASET_DIR RESULTS_DIR REPO_ROOT RECORDS_NPZ OUT_DIR

Figures: graphical-abstract stat tiles, oracle rank of each model's first choice
(segmented bars), food-group confusion matrices, per-patient regret ridgelines,
ranked personalization coefficients, a subgroup dumbbell chart, and a
single-patient case study. Every plotted number is also written to CSV.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde

HERE = Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fs = _load("figstyle")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
ALL = fs.METHODS + (fs.REFERENCE,)
GROUPS = {
    "Fruit": ["Apple", "Pear", "Banana", "Orange", "Orange juice", "Strawberries", "Dried apricots", "Dried prunes"],
    "Vegetables": ["Tomato", "Cucumber", "Onion", "Garlic", "Asparagus", "Cauliflower", "White mushrooms",
                   "Raw spinach", "Red bell pepper"],
    "Legumes": ["Green peas", "Kidney beans", "Lentils", "Chickpeas"],
    "Grains & starch": ["Boiled potato", "White rice", "Wheat pasta", "Rye bread", "Whole-wheat bread", "Oatmeal"],
    "Dairy": ["2% milk", "Whole-milk yogurt", "Cheddar cheese"],
    "Meat, fish, egg": ["Chicken breast", "Atlantic salmon", "Hard-boiled egg"],
    "Fats & nuts": ["Olive oil", "Peanut butter", "Avocado"],
}
DESCRIPTORS = ("Fat", "Protein", "Carbohydrate", "Fiber", "Sugars", "Vitamin C", "Cholesterol", "Niacin",
               "Riboflavin", "Excess fructose", "Fructan", "GOS", "Lactose", "Sorbitol", "Mannitol",
               "Polyols (unsplit)")
RANK_BUCKETS = ((1, 1, "Oracle-best"), (2, 3, "2nd–3rd"), (4, 5, "4th–5th"), (6, 10, "6th–10th"),
                (11, 36, "11th–36th"))
RANK_COLORS = ("#0d366b", "#256abf", "#3987e5", "#6da7ec", "#b7d3f6")


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_predictions(data, results, model_mod, foods):
    """Test predictions for every method, plus a population-only refit, with oracle burdens."""
    out = {"pred": {m: [] for m in ALL}, "truth": [], "seed": [], "scen": [], "pid": [], "theta": []}
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"]
    for s_idx, scen in enumerate(SCENARIOS):
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            train, test = (np.asarray(splits[k], int) for k in ("train", "test"))
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            with np.load(folder / "oracle.npz") as z:
                out["truth"].append(z["means"][test].mean(-1))
            chosen = sel[cohort]["selected"]
            model = model_mod.fit_population(raw, ctx, act, train, foods, chosen["population_ridge"])
            out["pred"]["gbdt"].append(np.load(results / f"gbdt_pruned_components_comparison/predictions/{cohort}.npz")
                                       ["selected2d_pruned"])
            out["pred"][fs.REFERENCE].append(model_mod.predict_population_only(raw, ctx, act, test, foods, model))
            base = np.load(results / f"single_step_results/predictions/{cohort}.npz")
            for m in fs.METHODS[1:]:
                out["pred"][m].append(base[m])
            # Final online-ridge coefficients from each test patient's full factual history.
            lam = chosen["patient_lambda"]
            for p in test:
                drivers = model_mod._drivers(ctx, int(p))
                F, R = [], []
                for t in range(raw.shape[1] - 1):
                    x = (model_mod.make_design(raw[p, t, -2:], ctx[p, t, 0], drivers, foods) - model["center"]) / model["scale"]
                    a = int(act[p, t + 1])
                    F.append(foods[a]); R.append(model_mod.logit(raw[p, t + 1, -2:]) - x[a] @ model["weights"])
                F, R = np.array(F), np.array(R)
                out["theta"].append(np.linalg.solve(F.T @ F + lam * np.eye(16), F.T @ R))
            out["seed"].append(np.full(len(test), seed)); out["scen"].append(np.full(len(test), s_idx))
            out["pid"] += [(cohort, int(p)) for p in test]
    for k in ("truth", "seed", "scen", "theta"):
        out[k] = np.concatenate(out[k]) if k != "theta" else np.array(out[k])
    out["pred"] = {m: np.concatenate(v) for m, v in out["pred"].items()}
    return out


def fig_tiles(out, tables):
    tiles = [("38.5%", "top-1 agreement with the\noracle-best food", "Baselines: 27.8% to 31.9%"),
             ("−39 to −49%", "expected regret against\neach adapted baseline", "0.024 vs 0.040 to 0.048"),
             ("+6.2 pp", "top-1 from the online-ridge\npatient layer alone", "Same fit, layer switched off"),
             ("10", "training patients per cohort\nto beat every baseline", "Baselines trained on 70")]
    fig = plt.figure(figsize=(6.9, 1.55))
    for k, (big, label, note) in enumerate(tiles):
        ax = fig.add_axes([k * 0.25 + 0.006, 0.02, 0.238, 0.96])
        ax.set_axis_off()
        ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor="#f4f8fd", edgecolor="#cde2fb", lw=0.8, transform=ax.transAxes))
        ax.text(0.09, 0.70, big, fontsize=19 if len(big) < 9 else 14.5, fontweight="bold", color=fs.COLORS["gbdt"], transform=ax.transAxes,
                va="center")
        ax.text(0.09, 0.38, label, fontsize=7.2, color=fs.INK, transform=ax.transAxes, va="center", linespacing=1.2)
        ax.text(0.09, 0.12, note, fontsize=6.2, color=fs.INK2, transform=ax.transAxes, va="center")
    fs.save(fig, tables.parent, "gallery_stat_tiles")
    write_csv(tables / "gallery_stat_tiles.csv", [{"value": t[0], "label": t[1].replace("\n", " "), "note": t[2]}
                                                  for t in tiles])


def fig_rank_bars(D, tables):
    truth = D["truth"]
    order = np.argsort(np.argsort(truth, -1), -1) + 1  # oracle rank of every food (1 = best)
    rows, shares = [], {}
    for m in ALL:
        choice = D["pred"][m].mean(-1).argmin(-1)
        rank = np.take_along_axis(order, choice[..., None], -1)[..., 0].ravel()
        shares[m] = [((rank >= lo) & (rank <= hi)).mean() * 100 for lo, hi, _ in RANK_BUCKETS]
        rows += [{"method": m, "bucket": b[2], "share_pct": s} for b, s in zip(RANK_BUCKETS, shares[m])]
    shares["random"] = [(hi - lo + 1) / 36 * 100 for lo, hi, _ in RANK_BUCKETS]
    rows += [{"method": "random", "bucket": b[2], "share_pct": s} for b, s in zip(RANK_BUCKETS, shares["random"])]
    names = list(ALL) + ["random"]
    labels = [fs.LABELS.get(m, "Uniform random") for m in names]
    fig, ax = plt.subplots(figsize=(6.9, 2.9))
    for i, m in enumerate(names):
        y = len(names) - 1 - i
        left = 0.0
        for k, s in enumerate(shares[m]):
            ax.barh(y, s, left=left, height=0.62, color=RANK_COLORS[k], edgecolor="white", lw=1.0)
            if s >= 6:
                ax.text(left + s / 2, y, f"{s:.0f}%", ha="center", va="center", fontsize=6.3,
                        color="white" if k < 3 else fs.INK)
            left += s
    ax.set_yticks(range(len(names))[::-1]); ax.set_yticklabels(labels, fontsize=7)
    for tick, m in zip(ax.get_yticklabels(), names):
        if m == "gbdt":
            tick.set_fontweight("bold"); tick.set_color(fs.INK)
    ax.set_xlim(0, 100); ax.set_xlabel("Share of test decisions (%)")
    ax.grid(False); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in RANK_COLORS]
    ax.legend(handles, [b[2] for b in RANK_BUCKETS], ncol=5, loc="upper center", bbox_to_anchor=(0.45, 1.16),
              fontsize=6.5, title="Oracle rank of the model's first choice", title_fontsize=6.8)
    fs.save(fig, tables.parent, "gallery_choice_rank_bars")
    write_csv(tables / "gallery_choice_rank_bars.csv", rows)


def fig_group_confusion(D, names, tables):
    group_of = {}
    for g, members in GROUPS.items():
        for f in members:
            group_of[names.index(f)] = g
    glist = list(GROUPS)
    gidx = np.array([glist.index(group_of[j]) for j in range(36)])
    best = gidx[D["truth"].argmin(-1).ravel()]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw={"wspace": 0.08})
    rows = []
    for p, m in enumerate(("gbdt", "causal_transformer")):
        ax = axes[p]
        rec = gidx[D["pred"][m].mean(-1).argmin(-1).ravel()]
        M = np.zeros((len(glist), len(glist)))
        for i in range(len(glist)):
            mask = best == i
            for j in range(len(glist)):
                M[i, j] = (rec[mask] == j).mean() * 100 if mask.any() else np.nan
                rows.append({"method": m, "oracle_best_group": glist[i], "recommended_group": glist[j],
                             "row_share_pct": M[i, j], "n_rows": int(mask.sum())})
        im = ax.imshow(M, cmap=fs.SEQ, vmin=0, vmax=100)
        for i in range(len(glist)):
            for j in range(len(glist)):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] > 55 else fs.INK2,
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(len(glist))); ax.set_xticklabels(glist, rotation=45, ha="right", fontsize=6.3)
        ax.set_yticks(range(len(glist)))
        ax.set_yticklabels([f"{g} ({(best == i).mean() * 100:.0f}%)" for i, g in enumerate(glist)] if p == 0 else [],
                           fontsize=6.3)
        ax.set_title(f"{fs.LABELS[m]}: group agreement {np.trace(M * np.bincount(best, minlength=7)[:, None] / len(best)) :.0f}%",
                     fontsize=7.2, loc="left")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        fs.panel_label(ax, "ab"[p])
    axes[0].set_ylabel("Food group of the oracle-best food\n(share of decisions)", fontsize=7)
    fig.text(0.5, -0.12, "Food group the model recommends (row percentages)", ha="center", fontsize=7, color=fs.INK2)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    fs.save(fig, tables.parent, "gallery_food_group_confusion")
    write_csv(tables / "gallery_food_group_confusion.csv", rows)


def fig_ridgeline(D, tables):
    truth = D["truth"]
    opt = truth.min(-1)
    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    xs = np.linspace(0, 0.14, 400)
    rows = []
    order = sorted(ALL, key=lambda m: -np.median(
        (np.take_along_axis(truth, D["pred"][m].mean(-1).argmin(-1)[..., None], -1)[..., 0] - opt).mean(-1)))
    for i, m in enumerate(order):
        chosen = np.take_along_axis(truth, D["pred"][m].mean(-1).argmin(-1)[..., None], -1)[..., 0]
        per_patient = (chosen - opt).mean(-1)
        dens = gaussian_kde(per_patient, bw_method=0.25)(xs)
        dens = dens / dens.max() * 0.9
        base = i
        color = fs.COLORS[m]
        ax.fill_between(xs, base, base + dens, color=color, alpha=0.30 if m != "gbdt" else 0.45, lw=0, zorder=10 - i)
        ax.plot(xs, base + dens, color=color, lw=1.3, zorder=10 - i, ls="--" if m == fs.REFERENCE else "-")
        med = np.median(per_patient)
        ax.plot([med, med], [base, base + 0.9 * gaussian_kde(per_patient, bw_method=0.25)(med)[0] /
                             gaussian_kde(per_patient, bw_method=0.25)(xs).max()], color=fs.INK, lw=1.0, zorder=11)
        ax.text(0.075, base + 0.42, f"{fs.LABELS[m]}   median {med:.3f}", fontsize=6.6, color=fs.INK, va="center",
                ha="left", fontweight="bold" if m == "gbdt" else "normal")
        rows.append({"method": m, "median": med, "p25": np.percentile(per_patient, 25),
                     "p75": np.percentile(per_patient, 75), "share_below_0.02": (per_patient < 0.02).mean()})
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.142); ax.set_xlabel("Mean expected regret per test patient (29 decisions each)")
    fs.save(fig, tables.parent, "gallery_regret_ridgeline")
    write_csv(tables / "gallery_regret_ridgeline.csv", rows)


def fig_coefficients(D, tables):
    theta = D["theta"]  # (patients, 16, 2)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.1), gridspec_kw={"wspace": 0.9})
    rows = []
    for h, (ax, head, color) in enumerate(zip(axes, ("GI", "MH"), (fs.COLORS["gbdt"], fs.COLORS["doflow"]))):
        mag = np.abs(theta[:, :, h]).mean(0)
        pos = (theta[:, :, h] > 0).mean(0) * 100
        order = np.argsort(mag)
        ax.barh(range(16), mag[order], color=color, height=0.68, lw=0)
        for y, j in enumerate(order):
            ax.text(mag[j] + mag.max() * 0.02, y, f"{pos[j]:.0f}% raise risk", va="center", fontsize=5.8,
                    color=fs.INK2)
        ax.set_yticks(range(16)); ax.set_yticklabels([DESCRIPTORS[j] for j in order], fontsize=6.5)
        ax.set_xlim(0, mag.max() * 1.55)
        ax.set_xlabel(rf"Mean $|\theta|$ across test patients ({head} head)")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{head}: how strongly patients' responses\ndiffer by food property", fontsize=7.2, loc="left")
        fs.panel_label(ax, "ab"[h])
        rows += [{"head": head, "descriptor": DESCRIPTORS[j], "mean_abs_theta": mag[j], "share_positive_pct": pos[j]}
                 for j in range(16)]
    fs.save(fig, tables.parent, "gallery_personalization_coefficients")
    write_csv(tables / "gallery_personalization_coefficients.csv", rows)


def fig_dumbbell(rec, tables):
    r = rec
    groups = []
    for s, lab in enumerate(fs.SCENARIO_LABELS):
        groups.append(("Scenario", lab, r["scenario"] == s))
    sev = np.digitize(0.5 * (r["gi"] + r["mh"]), [0.25, 0.5, 0.75])
    for b, lab in enumerate(("Minimal", "Mild", "Moderate", "Severe")):
        groups.append(("Symptom burden", lab, sev == b))
    q = np.quantile(r["rarity"], [0.2, 0.8])
    if q[0] < q[1]:   # profile rarity is degenerate when every test profile repeats in training
        groups += [("Profile", "Typical (Q1)", r["rarity"] <= q[0]), ("Profile", "Rarest (Q5)", r["rarity"] >= q[1])]
    groups += [("History", "Decisions 0–4", r["t"] <= 4), ("History", "Decisions 24–28", r["t"] >= 24)]
    groups += [("All", "All decisions", np.ones_like(r["t"], bool))]
    fig, ax = plt.subplots(figsize=(6.9, 3.6))
    rows = []
    ys = np.arange(len(groups))[::-1]
    for y, (cat, lab, mask) in zip(ys, groups):
        vals = {m: fs.cluster_boot(r[f"{m}_regret"][mask], r["seed"][mask]) for m in ("gbdt", fs.REFERENCE,
                                                                                    "causal_transformer")}
        a, b = vals[fs.REFERENCE][0], vals["gbdt"][0]
        ax.plot([a, b], [y, y], color=fs.AXIS, lw=2.2, solid_capstyle="round", zorder=1)
        ax.plot(a, y, "o", mfc="white", mec=fs.MUTED, mew=1.3, ms=6, zorder=3)
        ax.plot(b, y, "o", color=fs.COLORS["gbdt"], ms=6, zorder=4)
        ax.plot(vals["causal_transformer"][0], y, "v", color=fs.COLORS["causal_transformer"], ms=5, zorder=2)
        ax.text(max(a, b, vals["causal_transformer"][0]) + 0.0012, y, f"−{(1 - b / a) * 100:.0f}%", va="center",
                fontsize=6.3, color=fs.INK2)
        rows.append({"category": cat, "group": lab, "n": int(mask.sum()), "population_only": a, "gbdt": b,
                     "causal_transformer": vals["causal_transformer"][0], "relative_reduction_pct": (1 - b / a) * 100})
    ax.set_yticks(ys); ax.set_yticklabels([f"{c}: {l}" if c != "All" else l for c, l, _ in groups], fontsize=6.8)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlabel("Expected regret (lower is better)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=fs.MUTED, mew=1.3, ms=6),
               plt.Line2D([], [], marker="o", ls="none", color=fs.COLORS["gbdt"], ms=6),
               plt.Line2D([], [], marker="v", ls="none", color=fs.COLORS["causal_transformer"], ms=5)]
    ax.legend(handles, ["DIGEST, population only", "DIGEST (with patient layer)", "Causal Transformer"], ncol=3,
              loc="upper center", bbox_to_anchor=(0.45, 1.1), fontsize=6.5)
    ax.text(1.0, -0.2, "Percentages: regret reduction from the patient layer", transform=ax.transAxes,
            ha="right", fontsize=6.2, color=fs.INK2)
    fs.save(fig, tables.parent, "gallery_personalization_dumbbell")
    write_csv(tables / "gallery_personalization_dumbbell.csv", rows)


def fig_case_study(D, data, results, model_mod, foods, names, tables, which="max"):
    truth = D["truth"]
    opt = truth.min(-1)
    hit = {m: (np.take_along_axis(truth, D["pred"][m].mean(-1).argmin(-1)[..., None], -1)[..., 0] <= opt + 1e-8)
           for m in ("gbdt", fs.REFERENCE)}
    gain = hit["gbdt"].sum(-1) - hit[fs.REFERENCE].sum(-1)
    if which == "max":
        i = int(np.argmax(gain))  # the test patient with the largest personalization gain
        how = "chosen as the largest personalization gain"
        name = "gallery_patient_case_study"
    else:
        # A typical patient: regret reduction from the patient layer closest to the median
        # across test patients; ties broken by DIGEST regret closest to its median.
        reg = {m: (np.take_along_axis(truth, D["pred"][m].mean(-1).argmin(-1)[..., None], -1)[..., 0] - opt).mean(-1)
               for m in ("gbdt", fs.REFERENCE)}
        red = reg[fs.REFERENCE] - reg["gbdt"]
        score = np.abs(red - np.median(red)) + 1e-3 * np.abs(reg["gbdt"] - np.median(reg["gbdt"]))
        i = int(np.argmin(score))
        how = "chosen as the median personalization gain"
        name = "gallery_patient_case_study_median"
    cohort, pid = D["pid"][i]
    folder = data / cohort
    splits = json.loads((folder / "manifest.json").read_text())["splits"]
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"][cohort]["selected"]
    with np.load(folder / "observed.npz") as z:
        raw, ctx, act = z["raw"], z["contexts"], z["actions"]
    model = model_mod.fit_population(raw, ctx, act, np.asarray(splits["train"], int), foods, sel["population_ridge"])
    drivers = model_mod._drivers(ctx, pid)
    thetas, F, R = [], [], []
    for t in range(29):
        thetas.append(np.zeros((16, 2)) if not F else np.linalg.solve(
            np.array(F).T @ np.array(F) + sel["patient_lambda"] * np.eye(16), np.array(F).T @ np.array(R)))
        x = (model_mod.make_design(raw[pid, t, -2:], ctx[pid, t, 0], drivers, foods) - model["center"]) / model["scale"]
        a = int(act[pid, t + 1])
        F.append(foods[a]); R.append(model_mod.logit(raw[pid, t + 1, -2:]) - x[a] @ model["weights"])
    thetas = np.array(thetas)
    rank = np.argsort(np.argsort(truth[i], -1), -1) + 1
    g_choice = D["pred"]["gbdt"][i].mean(-1).argmin(-1)
    p_choice = D["pred"][fs.REFERENCE][i].mean(-1).argmin(-1)
    g_rank = rank[np.arange(29), g_choice]; p_rank = rank[np.arange(29), p_choice]

    fig = plt.figure(figsize=(6.9, 4.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 0.75, 1.6], hspace=0.35)
    ax = fig.add_subplot(gs[0])
    ax.plot(range(30), raw[pid, :, -2], color=fs.COLORS["gbdt"], lw=1.5, marker="o", ms=2.5, label="GI burden")
    ax.plot(range(30), raw[pid, :, -1], color=fs.COLORS["doflow"], lw=1.5, marker="s", ms=2.5, label="MH burden")
    ax.set_xlim(-0.5, 29.5); ax.set_ylim(0, 1); ax.set_ylabel("Observed burden")
    ax.legend(ncol=2, fontsize=6.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.set_title(f"Test patient {pid} ({cohort.replace('_', ' ')}), {how}\n"
                 f"DIGEST {hit['gbdt'][i].sum()}/29 oracle-best picks, population only {hit[fs.REFERENCE][i].sum()}/29",
                 fontsize=6.9, loc="left")
    ax.tick_params(labelbottom=False)
    fs.panel_label(ax, "a")
    ax = fig.add_subplot(gs[1])
    for y, (rk, lab) in enumerate(((p_rank, "Population only"), (g_rank, "DIGEST"))):
        for t, v in enumerate(rk):
            color = RANK_COLORS[next(k for k, (lo, hi, _) in enumerate(RANK_BUCKETS) if lo <= v <= hi)]
            ax.add_patch(plt.Rectangle((t - 0.42, y - 0.36), 0.84, 0.72, color=color, lw=0))
            if v <= 10:
                ax.text(t, y, str(v), ha="center", va="center", fontsize=5.6,
                        color="white" if v <= 5 else fs.INK)
    ax.set_xlim(-0.5, 29.5); ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Population only", "DIGEST"], fontsize=6.6)
    ax.grid(False); ax.tick_params(labelbottom=False, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Oracle rank of each recommendation (1 = oracle-best; darker is better)", fontsize=7, loc="left",
                 color=fs.INK2)
    fs.panel_label(ax, "b")
    ax = fig.add_subplot(gs[2])
    lim = np.abs(thetas[..., 0]).max()
    im = ax.imshow(thetas[..., 0].T, aspect="auto", cmap=fs.DIV, norm=TwoSlopeNorm(0, -lim, lim),
                   extent=[-0.5, 28.5, 15.5, -0.5])
    ax.set_yticks(range(16)); ax.set_yticklabels(DESCRIPTORS, fontsize=5.8)
    ax.set_xlim(-0.5, 29.5); ax.set_xlabel("Decision index t")
    ax.grid(False)
    ax.set_title("GI patient coefficients θ before each decision (red raises predicted GI burden)", fontsize=7,
                 loc="left", color=fs.INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=5.5)
    fs.panel_label(ax, "c")
    fs.save(fig, tables.parent, name)
    write_csv(tables / f"{name}.csv",
              [{"t": t, "gi": raw[pid, t, -2], "mh": raw[pid, t, -1], "gbdt_choice": names[g_choice[t]],
                "gbdt_oracle_rank": int(g_rank[t]), "population_only_choice": names[p_choice[t]],
                "population_only_oracle_rank": int(p_rank[t])} for t in range(29)])


def main():
    data, results, repo, recfile, out = map(Path, sys.argv[1:6])
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    spec = importlib.util.spec_from_file_location("pg", repo / "src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py")
    model_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_mod)
    catalog = json.loads((data / "food_catalog.json").read_text())
    foods, _ = model_mod.catalog_features(catalog)
    names = [fs.short_name(f["name"]) for f in catalog["foods"]]
    D = load_predictions(data, results, model_mod, foods)
    rec = dict(np.load(recfile))
    fig_tiles(out, tables)
    fig_rank_bars(D, tables)
    fig_group_confusion(D, names, tables)
    fig_ridgeline(D, tables)
    fig_coefficients(D, tables)
    fig_dumbbell(rec, tables)
    fig_case_study(D, data, results, model_mod, foods, names, tables, "max")
    fig_case_study(D, data, results, model_mod, foods, names, tables, "median")


if __name__ == "__main__":
    main()
