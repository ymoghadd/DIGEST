"""Data distribution figures for the v5 development cohorts.

Usage: python -P -E data_distribution_figures.py DATASET_DIR RECORDS_NPZ OUT_DIR
Uses every patient in the 45 development cohorts (seeds 303101-303115). The
records file (robustness_compute.py) supplies test-patient profile rarity.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("figstyle", Path(__file__).with_name("figstyle.py"))
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
DRIVERS = ("GI abdominal pain", "GI bloating", "MH depressed mood", "MH stress")
DESCRIPTORS = ("Fat", "Protein", "Carbohydrate", "Fiber", "Sugars", "Vitamin C", "Cholesterol",
               "Niacin", "Riboflavin", "Excess fructose", "Fructan", "GOS", "Lactose", "Sorbitol",
               "Mannitol", "Polyols (unsplit)")
STYLES = ("-", "--", ":")




def load(data):
    out = {s: {"gi": [], "mh": [], "ctx": [], "drivers": [], "base": [], "burden": [],
               "best": [], "logged": []} for s in SCENARIOS}
    for scen in SCENARIOS:
        for seed in SEEDS:
            folder = data / f"{scen}_{seed}"
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            with np.load(folder / "oracle.npz") as z:
                burden = z["means"].mean(-1)
            d = out[scen]
            d["gi"].append(raw[:, :, -2]); d["mh"].append(raw[:, :, -1])
            d["ctx"].append(ctx[:, :, 0].ravel())
            d["drivers"].append(ctx[:, 0, -20:][:, [0, 1, 7, 9]])
            d["base"].append(raw[:, 0, -2:])
            d["burden"].append(burden.reshape(-1, burden.shape[-1]))
            d["best"].append(burden.argmin(-1).ravel()); d["logged"].append(act[:, 1:].ravel())
    for scen in SCENARIOS:
        for k in out[scen]:
            out[scen][k] = np.concatenate(out[scen][k])
    return out


def hist_lines(ax, series, bins, xlabel, density=True):
    for k, (label, x) in enumerate(series):
        h, e = np.histogram(x, bins=bins, density=density)
        ax.stairs(h, e, color=fs.SCENARIO_COLORS[k], lw=1.4, ls=STYLES[k], label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.grid(axis="x", visible=False)


def fig_states(D, out, rows):
    fig = plt.figure(figsize=(6.9, 4.6))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.42)
    bins = np.linspace(0, 1, 41)
    for k, (key, name) in enumerate((("gi", "GI"), ("mh", "MH"))):
        ax = fig.add_subplot(gs[0, k])
        hist_lines(ax, [(lab, D[s][key].ravel()) for lab, s in zip(fs.SCENARIO_LABELS, SCENARIOS)],
                   bins, f"{name} burden (all 30 states)")
        fs.panel_label(ax, "ab"[k])
        for lab, s in zip(fs.SCENARIO_LABELS, SCENARIOS):
            x = D[s][key].ravel()
            rows.append({"figure": "states", "quantity": f"{name} burden", "scenario": lab,
                         "mean": x.mean(), "sd": x.std(), "p05": np.percentile(x, 5),
                         "median": np.median(x), "p95": np.percentile(x, 95)})
    axes0 = fig.axes[0]
    axes0.legend(loc="upper right", fontsize=6.3, handlelength=2.2)
    # (c) joint GI-MH density, pooled.
    ax = fig.add_subplot(gs[0, 2])
    gi = np.concatenate([D[s]["gi"].ravel() for s in SCENARIOS])
    mh = np.concatenate([D[s]["mh"].ravel() for s in SCENARIOS])
    h, xe, ye = np.histogram2d(gi, mh, bins=40, range=[[0, 1], [0, 1]])
    im = ax.imshow(np.log10(h.T + 1), origin="lower", extent=[0, 1, 0, 1], cmap=fs.SEQ, aspect="equal")
    ax.set_xlabel("GI burden"); ax.set_ylabel("MH burden"); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    cb.set_label("log10(states + 1)", fontsize=6.5)
    ax.set_title(f"Joint density (r = {np.corrcoef(gi, mh)[0, 1]:.2f})", fontsize=7, loc="left")
    fs.panel_label(ax, "c")
    # (d, e) trajectories: median and interquartile band, plus a few patients.
    rng = np.random.default_rng(3)
    for k, (key, name, color) in enumerate((("gi", "GI", fs.COLORS["gbdt"]), ("mh", "MH", fs.COLORS["doflow"]))):
        ax = fig.add_subplot(gs[1, k])
        x = np.concatenate([D[s][key] for s in SCENARIOS])
        for i in rng.choice(len(x), 12, replace=False):
            ax.plot(range(30), x[i], color=fs.AXIS, lw=0.6, zorder=1)
        q25, q50, q75 = np.percentile(x, [25, 50, 75], axis=0)
        ax.fill_between(range(30), q25, q75, color=color, alpha=0.18, lw=0, zorder=2)
        ax.plot(range(30), q50, color=color, lw=1.8, zorder=3)
        ax.set_ylim(0, 1); ax.set_xlabel("State index t"); ax.set_ylabel(f"{name} burden")
        ax.set_title("Median and IQR; gray: 12 patients", fontsize=6.5, loc="left", color=fs.INK2)
        fs.panel_label(ax, "de"[k])
    # (f) context.
    ax = fig.add_subplot(gs[1, 2])
    ctx = D["weak"]["ctx"]
    h, e = np.histogram(ctx, bins=40, density=True)
    ax.stairs(h, e, color=fs.COLORS["gbdt"], lw=1.4, fill=False)
    xs = np.linspace(-2.6, 2.6, 200)
    ax.plot(xs, np.exp(-xs ** 2 / (2 * 0.36)) / np.sqrt(2 * np.pi * 0.36), color=fs.INK2, lw=0.9, ls="--")
    ax.set_title("Dashed: N(0, 0.6²)", fontsize=6.5, loc="left", color=fs.INK2)
    ax.set_xlabel("Context c_t"); ax.set_ylabel("Density"); ax.grid(axis="x", visible=False)
    fs.panel_label(ax, "f")
    fs.save(fig, out, "data_symptom_distributions")


def fig_patients(D, rarity, out, rows):
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.5), gridspec_kw={"hspace": 0.7, "wspace": 0.45})
    drivers = D["weak"]["drivers"]  # identical across scenarios (same resampled patients)
    base = D["weak"]["base"]
    panels = [(drivers[:, k], DRIVERS[k], np.linspace(0, 1, 21)) for k in range(4)]
    panels += [(base[:, 0], "Baseline GI burden", np.linspace(0, 1, 26)),
               (base[:, 1], "Baseline MH burden", np.linspace(0, 1, 26)),
               (rarity, "Test-profile rarity", 30)]
    for k, (x, label, bins) in enumerate(panels):
        ax = axes.flat[k]
        h, e = np.histogram(x, bins=bins)
        ax.bar(e[:-1], h / h.sum() * 100, width=np.diff(e) * 0.9, align="edge", color=fs.COLORS["gbdt"],
               lw=0)
        ax.set_xlabel(label, fontsize=7); ax.grid(axis="x", visible=False)
        if k % 4 == 0:
            ax.set_ylabel("Patients (%)")
        ax.set_title(f"median {np.median(x):.2f}", fontsize=6.2, loc="right", color=fs.INK2)
        rows.append({"figure": "patients", "quantity": label, "scenario": "pooled", "mean": x.mean(),
                     "sd": x.std(), "p05": np.percentile(x, 5), "median": np.median(x),
                     "p95": np.percentile(x, 95)})
        fs.panel_label(ax, "abcdefg"[k])
    # (h) correlation of the four drivers and baseline states.
    ax = axes.flat[7]
    M = np.corrcoef(np.c_[drivers, base].T)
    im = ax.imshow(M, cmap=fs.DIV.reversed(), norm=TwoSlopeNorm(0, -1, 1))
    labels = ["Pain", "Bloat", "Mood", "Stress", "GI₀", "MH₀"]
    ax.set_xticks(range(6)); ax.set_xticklabels(labels, rotation=90, fontsize=5.6)
    ax.set_yticks(range(6)); ax.set_yticklabels(labels, fontsize=5.6)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Correlation", fontsize=7)
    fs.panel_label(ax, "h")
    fs.save(fig, out, "data_patient_profiles")


def fig_oracle(D, out, rows):
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3), gridspec_kw={"wspace": 0.42})
    ax = axes[0]
    allb = np.concatenate([D[s]["burden"].ravel() for s in SCENARIOS])
    best = np.concatenate([D[s]["burden"].min(-1) for s in SCENARIOS])
    for x, label, color, ls in ((allb, "All 36 candidates", fs.MUTED, "-"),
                                (best, "Best candidate", fs.COLORS["gbdt"], "-")):
        h, e = np.histogram(x, bins=np.linspace(0, 1, 51), density=True)
        ax.stairs(h, e, color=color, lw=1.4, ls=ls, label=label)
    ax.set_xlabel("Oracle burden ½(GI + MH)"); ax.set_ylabel("Density")
    ax.legend(fontsize=6.3, loc="upper left", bbox_to_anchor=(0.45, 1.0))
    ax.grid(axis="x", visible=False)
    fs.panel_label(ax, "a")
    ax = axes[1]
    srt = np.concatenate([np.sort(D[s]["burden"], -1) for s in SCENARIOS])
    margin = srt[:, 1] - srt[:, 0]
    bins = np.logspace(-6, np.log10(0.2), 50)
    h, e = np.histogram(np.clip(margin, 1e-6, None), bins=bins)
    ax.stairs(h / h.sum() * 100, e, color=fs.COLORS["gbdt"], lw=1.4, fill=True, alpha=0.35)
    ax.stairs(h / h.sum() * 100, e, color=fs.COLORS["gbdt"], lw=1.2)
    ax.set_xscale("log")
    med = np.median(margin)
    ax.axvline(med, color=fs.INK2, lw=0.9, ls="--")
    ax.set_title(f"Dashed: median {med:.4f}", fontsize=6.5, loc="left", color=fs.INK2)
    ax.set_xlabel("Best-to-second oracle margin (log)"); ax.set_ylabel("Decisions (%)")
    ax.grid(axis="x", visible=False)
    fs.panel_label(ax, "b")
    ax = axes[2]
    spread = srt[:, -1] - srt[:, 0]
    h, e = np.histogram(spread, bins=40)
    ax.stairs(h / h.sum() * 100, e, color=fs.COLORS["gbdt"], lw=1.4, fill=True, alpha=0.35)
    ax.stairs(h / h.sum() * 100, e, color=fs.COLORS["gbdt"], lw=1.2)
    ax.set_xlabel("Best-to-worst oracle spread"); ax.set_ylabel("Decisions (%)")
    ax.grid(axis="x", visible=False)
    fs.panel_label(ax, "c")
    for label, x in (("oracle burden, all candidates", allb), ("oracle burden, best", best),
                     ("best-to-second margin", margin), ("best-to-worst spread", spread)):
        rows.append({"figure": "oracle", "quantity": label, "scenario": "pooled", "mean": x.mean(),
                     "sd": x.std(), "p05": np.percentile(x, 5), "median": np.median(x),
                     "p95": np.percentile(x, 95)})
    fs.save(fig, out, "data_oracle_distributions")


def fig_foods(D, names, out, rows):
    burden = np.concatenate([D[s]["burden"] for s in SCENARIOS])
    best = np.concatenate([D[s]["best"] for s in SCENARIOS])
    logged = np.concatenate([D[s]["logged"] for s in SCENARIOS])
    order = np.argsort(np.median(burden, axis=0))
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 5.6), sharey=True,
                             gridspec_kw={"width_ratios": [2.4, 1.6, 1.0], "wspace": 0.08})
    ax = axes[0]
    data = [burden[:, j] for j in order]
    bp = ax.boxplot(data, vert=False, widths=0.6, showfliers=False, patch_artist=True,
                    medianprops={"color": fs.INK, "lw": 1.1}, whiskerprops={"color": fs.MUTED, "lw": 0.8},
                    capprops={"color": fs.MUTED, "lw": 0.8},
                    boxprops={"facecolor": "#cde2fb", "edgecolor": fs.COLORS["gbdt"], "lw": 0.8})
    ax.set_yticks(range(1, 37)); ax.set_yticklabels([fs.short_name(names[j]) for j in order], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel("Oracle burden (5th to 95th percentile whiskers)")
    for w in bp["whiskers"]:
        pass
    ax.grid(axis="y", visible=False)
    fs.panel_label(ax, "a")
    ax = axes[1]
    share = np.bincount(best, minlength=36) / len(best) * 100
    for k, scen in enumerate(SCENARIOS):
        s = np.bincount(D[scen]["best"], minlength=36) / len(D[scen]["best"]) * 100
        ax.plot(s[order], np.arange(1, 37) + (k - 1) * 0.22, ls="none", marker="o", ms=2.8,
                color=fs.SCENARIO_COLORS[k], label=fs.SCENARIO_LABELS[k])
    ax.barh(np.arange(1, 37), share[order], height=0.7, color=fs.NEUTRAL, lw=0, zorder=1)
    for i, j in enumerate(order):
        if share[j] >= 5:
            ax.text(share[j] + 0.4, i + 1, f"{share[j]:.1f}%", va="center", fontsize=5.8, color=fs.INK2)
    ax.set_xlabel("Oracle-best share (%)"); ax.grid(axis="y", visible=False); ax.set_xlim(0, 23)
    ax.legend(loc="lower right", fontsize=6, title="Scenario", title_fontsize=6)
    fs.panel_label(ax, "b")
    ax = axes[2]
    lshare = np.bincount(logged, minlength=36) / len(logged) * 100
    ax.barh(np.arange(1, 37), lshare[order], height=0.7, color=fs.COLORS["gbdt"], lw=0)
    ax.axvline(100 / 36, color=fs.INK2, lw=0.8, ls="--")
    ax.set_xlim(0, 3.6)
    ax.set_xlabel("Logged share (%)\n(dashed: 1/36)"); ax.grid(axis="y", visible=False)
    fs.panel_label(ax, "c")
    for j in range(36):
        rows.append({"figure": "foods", "quantity": names[j], "scenario": "pooled",
                     "mean": burden[:, j].mean(), "sd": burden[:, j].std(),
                     "p05": np.percentile(burden[:, j], 5), "median": np.median(burden[:, j]),
                     "p95": np.percentile(burden[:, j], 95), "oracle_best_share": share[j],
                     "logged_share": lshare[j]})
    fs.save(fig, out, "data_food_oracle_burden")


def fig_catalog(catalog, out):
    z = np.asarray(catalog["standardized_features"], float)[:, :16]
    mask = np.asarray(catalog["feature_observed_mask"], int)[:, :16]
    names = [fs.short_name(f["name"]) for f in catalog["foods"]]
    shown = np.where(mask == 1, np.clip(z, -3, 3), np.nan)
    fig, ax = plt.subplots(figsize=(6.0, 6.6))
    im = ax.imshow(shown, cmap=fs.DIV.reversed(), norm=TwoSlopeNorm(0, -3, 3), aspect="auto")
    ax.set_facecolor("#ffffff")
    for i in range(36):
        for j in range(16):
            if mask[i, j] == 0:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#f4f4f2",
                                           edgecolor=fs.AXIS, hatch="////", lw=0))
    ax.axvline(8.5, color=fs.INK2, lw=0.8)
    ax.set_xticks(range(16)); ax.set_xticklabels(DESCRIPTORS, rotation=55, ha="right", fontsize=6.3)
    ax.set_yticks(range(36)); ax.set_yticklabels(names, fontsize=6.2)
    ax.text(4, -1.2, "Nutrients (USDA FDC)", ha="center", fontsize=7, color=fs.INK2)
    ax.text(12.5, -1.2, "FODMAP components (Liljebo 2020)", ha="center", fontsize=7, color=fs.INK2)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    cb.set_label("Standardized value (0 = menu mean; clipped at ±3)", fontsize=6.5)
    fs.save(fig, out, "data_food_descriptor_matrix")


def main():
    data, rec, out = map(Path, sys.argv[1:4])
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    catalog = json.loads((data / "food_catalog.json").read_text())
    names = [f["name"] for f in catalog["foods"]]
    D = load(data)
    r = np.load(rec)
    _, first = np.unique(np.c_[r["scenario"], r["seed"], r["patient"]], axis=0, return_index=True)
    rarity = r["rarity"][first]
    rows = []
    fig_states(D, out, rows)
    fig_patients(D, rarity, out, rows)
    fig_oracle(D, out, rows)
    fig_foods(D, names, out, rows)
    fig_catalog(catalog, out)
    keys = sorted({k for row in rows for k in row}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with open(tables / "data_distributions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
