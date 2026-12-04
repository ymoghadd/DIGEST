"""GI/MH weighting study: mismatch, sensitivity and learnable per-patient weights.

Usage: python -P -E preference_weights.py DATASET_DIR RESULTS_DIR OUT_DIR

The decision rule ranks foods by w*GI + (1-w)*MH. The weight is a preference, not a
quantity the symptom data identify, and the benchmark oracle itself is defined at
w = 0.5, so w cannot be fit to oracle outcomes without leaking the target. We
instead (a) score every assumed weight against every true weight, and (b) learn a
per-patient weight from simulated pairwise preference queries. The preference
model in (b) is an assumption: latent w_i ~ Beta(2, 2) and logistic choice noise.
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

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
W = np.round(np.linspace(0, 1, 11), 2)
QUERIES = (0, 1, 2, 3, 5, 10, 20)
TEMPERATURE = 0.03      # logistic choice noise on the burden scale
REPEATS = 5
GRID = np.linspace(0, 1, 201)
PRIOR = GRID * (1 - GRID)  # Beta(2, 2) up to a constant


def load(data, results):
    out = {"pred": {m: [] for m in fs.METHODS}, "truth": [], "seed": [], "patient_key": []}
    for scen in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            test = np.asarray(json.loads((data / cohort / "manifest.json").read_text())["splits"]["test"])
            with np.load(data / cohort / "oracle.npz") as z:
                out["truth"].append(z["means"][test])                      # (15, 29, 36, 2)
            out["pred"]["gbdt"].append(np.load(
                results / f"gbdt_pruned_components_comparison/predictions/{cohort}.npz")["selected2d_pruned"])
            base = np.load(results / f"single_step_results/predictions/{cohort}.npz")
            for m in fs.METHODS[1:]:
                out["pred"][m].append(base[m])
            out["seed"].append(np.full(len(test), seed))
            out["patient_key"] += [f"{cohort}:{p}" for p in test]
    for k in ("truth", "seed"):
        out[k] = np.concatenate(out[k])
    out["pred"] = {m: np.concatenate(v) for m, v in out["pred"].items()}
    return out


def score(pred, truth, w_model, w_true):
    """Per-patient mean top-1 and regret when ranking with w_model, scored at w_true.

    w_model and w_true are scalars or per-patient arrays.
    """
    wm = np.asarray(w_model, float).reshape(-1, 1, 1) if np.ndim(w_model) else w_model
    wt = np.asarray(w_true, float).reshape(-1, 1, 1) if np.ndim(w_true) else w_true
    pb = wm * pred[..., 0] + (1 - wm) * pred[..., 1]
    tb = wt * truth[..., 0] + (1 - wt) * truth[..., 1]
    choice = pb.argmin(-1)
    chosen = np.take_along_axis(tb, choice[..., None], -1)[..., 0]
    opt = tb.min(-1)
    return (chosen <= opt + 1e-8).mean(-1), (chosen - opt).mean(-1)


def elicit(pred, w_true, k, rng):
    """Posterior-mean weight from k noisy pairwise choices between candidate outcome profiles.

    Each query shows two (GI, MH) outcome profiles drawn from the patient's own
    predicted candidate outcomes; the patient picks the lower true-weighted burden
    with logistic noise. A Beta(2, 2) grid posterior gives the estimate.
    """
    n = len(pred)
    if k == 0:
        return np.full(n, 0.5)
    flat = pred.reshape(n, -1, 2)
    est = np.empty(n)
    for i in range(n):
        a = flat[i, rng.integers(0, flat.shape[1], k)]
        b = flat[i, rng.integers(0, flat.shape[1], k)]
        diff_true = (w_true[i] * (b[:, 0] - a[:, 0]) + (1 - w_true[i]) * (b[:, 1] - a[:, 1]))
        choose_a = rng.random(k) < 1 / (1 + np.exp(-diff_true / TEMPERATURE))
        diff_grid = GRID[:, None] * (b[:, 0] - a[:, 0]) + (1 - GRID[:, None]) * (b[:, 1] - a[:, 1])
        p_a = 1 / (1 + np.exp(-diff_grid / TEMPERATURE))
        like = np.where(choose_a, p_a, 1 - p_a).prod(axis=1)
        post = PRIOR * like
        est[i] = (GRID * post).sum() / post.sum()
    return est


def main():
    data, results, out = map(Path, sys.argv[1:4])
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    fs.apply()
    D = load(data, results)
    truth, seeds = D["truth"], D["seed"]
    gb = D["pred"]["gbdt"]
    rows = []

    # (a) Mismatch matrix for DIGEST.
    reg = np.zeros((len(W), len(W)))
    top = np.zeros((len(W), len(W)))
    for i, wm in enumerate(W):
        for j, wt in enumerate(W):
            t1, r = score(gb, truth, wm, wt)
            reg[i, j], top[i, j] = r.mean(), t1.mean()
            rows.append({"analysis": "mismatch", "method": "gbdt", "w_model": wm, "w_true": wt,
                         "top1": t1.mean(), "regret": r.mean()})
    # (b) Matched weight for every method.
    matched = {}
    for m in fs.METHODS:
        vals = []
        for w in W:
            t1, r = score(D["pred"][m], truth, w, w)
            vals.append((fs.cluster_boot(t1, seeds), fs.cluster_boot(r, seeds)))
            rows.append({"analysis": "matched", "method": m, "w_model": w, "w_true": w,
                         "top1": t1.mean(), "regret": r.mean()})
        matched[m] = vals
    # (c) How often the recommendation changes relative to w = 0.5.
    base_choice = (0.5 * gb[..., 0] + 0.5 * gb[..., 1]).argmin(-1)
    change = [((w * gb[..., 0] + (1 - w) * gb[..., 1]).argmin(-1) != base_choice).mean() for w in W]
    for w, c in zip(W, change):
        rows.append({"analysis": "changed_vs_0.5", "method": "gbdt", "w_model": w, "w_true": "",
                     "top1": "", "regret": "", "share_changed": c})

    if fs.NARROW:   # main-text width: 2 x 2, with the legend in the fourth cell
        fig, ax4 = plt.subplots(2, 2, figsize=(fs.W, 4.6), gridspec_kw={"wspace": 0.55, "hspace": 0.55})
        axes = [ax4[0, 0], ax4[0, 1], ax4[1, 0]]
        ax4[1, 1].set_axis_off()
    else:
        fig, axes = plt.subplots(1, 3, figsize=(fs.W, 2.45), gridspec_kw={"wspace": 0.85})
    ax = axes[0]
    im = ax.imshow(reg, origin="lower", cmap=fs.SEQ, extent=[-0.05, 1.05, -0.05, 1.05], aspect="equal")
    ax.plot([0, 1], [0, 1], color="white", lw=0.8, ls="--")
    ax.set_xlabel("True patient weight on GI"); ax.set_ylabel("Weight DIGEST assumes on GI")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    cb.ax.set_title("Regret", fontsize=6.5, loc="left", pad=4)
    fs.panel_label(ax, "a")
    ax = axes[1]
    for m in fs.METHODS:
        mean = np.array([v[1][0] for v in matched[m]])
        ax.plot(W, mean, marker=fs.MARKERS[m], ms=3.2, color=fs.COLORS[m], lw=1.3, label=fs.LABELS[m],
                zorder=3 if m == "gbdt" else 2)
        if m == "gbdt":
            ax.fill_between(W, [v[1][1] for v in matched[m]], [v[1][2] for v in matched[m]],
                            color=fs.COLORS[m], alpha=0.15, lw=0)
    ax.axvline(0.5, color=fs.INK2, lw=0.7, ls=":")
    ax.set_xlabel("GI weight (assumed = true)"); ax.set_ylabel("Expected regret")
    fs.panel_label(ax, "b")
    ax = axes[2]
    ax.plot(W, np.array(change) * 100, marker="o", ms=3.2, color=fs.COLORS["gbdt"], lw=1.4)
    ax.set_xlabel("GI weight"); ax.set_ylabel("Recommendations that differ\nfrom w = 0.5 (%)")
    fs.panel_label(ax, "c")
    handles, labels = axes[1].get_legend_handles_labels()
    if fs.NARROW:
        ax4[1, 1].legend(handles, labels, loc="center left", fontsize=7, title="Methods in (b)",
                         title_fontsize=7, alignment="left")
    else:
        fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.09), fontsize=6.5)
    fs.save(fig, out, "preference_weight_sensitivity")

    # (d) Learnable per-patient weights from pairwise preference queries.
    rng = np.random.default_rng(20261102)
    n = len(gb)
    learn = {k: {"top1": [], "regret": [], "abs_err": []} for k in QUERIES}
    oracle_w = {"top1": [], "regret": []}
    fixed = {"top1": [], "regret": []}
    extremeness = []
    for rep in range(REPEATS):
        w_true = rng.beta(2, 2, n)
        extremeness.append(np.abs(w_true - 0.5))
        t1, r = score(gb, truth, 0.5, w_true); fixed["top1"].append(t1); fixed["regret"].append(r)
        t1, r = score(gb, truth, w_true, w_true); oracle_w["top1"].append(t1); oracle_w["regret"].append(r)
        for k in QUERIES:
            w_hat = elicit(gb, w_true, k, rng)
            t1, r = score(gb, truth, w_hat, w_true)
            learn[k]["top1"].append(t1); learn[k]["regret"].append(r)
            learn[k]["abs_err"].append(np.abs(w_hat - w_true))
    seeds_rep = np.tile(seeds, REPEATS)
    ext = np.concatenate(extremeness)
    summ = {}
    for k in QUERIES:
        summ[k] = {key: fs.cluster_boot(np.concatenate(v), seeds_rep) for key, v in learn[k].items()}
        rows.append({"analysis": "learned_weight", "method": "gbdt", "w_model": f"k={k}", "w_true": "Beta(2,2)",
                     "top1": summ[k]["top1"][0], "regret": summ[k]["regret"][0],
                     "abs_err": summ[k]["abs_err"][0]})
    fix = {key: fs.cluster_boot(np.concatenate(v), seeds_rep) for key, v in fixed.items()}
    orc = {key: fs.cluster_boot(np.concatenate(v), seeds_rep) for key, v in oracle_w.items()}
    rows.append({"analysis": "learned_weight", "method": "gbdt", "w_model": "fixed 0.5", "w_true": "Beta(2,2)",
                 "top1": fix["top1"][0], "regret": fix["regret"][0]})
    rows.append({"analysis": "learned_weight", "method": "gbdt", "w_model": "true w_i", "w_true": "Beta(2,2)",
                 "top1": orc["top1"][0], "regret": orc["regret"][0]})
    # Gain by how far the patient's preference is from 50/50.
    bins = np.digitize(ext, [0.1, 0.2, 0.3])
    gain = {}
    for k in (5, 20):
        g = np.concatenate(fixed["regret"]) - np.concatenate(learn[k]["regret"])
        gain[k] = [fs.cluster_boot(g[bins == b], seeds_rep[bins == b]) for b in range(4)]
        for b, v in enumerate(gain[k]):
            rows.append({"analysis": "gain_by_extremeness", "method": "gbdt", "w_model": f"k={k}",
                         "w_true": ["<0.1", "0.1-0.2", "0.2-0.3", ">=0.3"][b], "top1": "", "regret": v[0]})

    if fs.NARROW:   # main-text width: (a) and (b) on top, (c) across the bottom
        fig = plt.figure(figsize=(fs.W, 4.6))
        gs = fig.add_gridspec(2, 2, wspace=0.45, hspace=0.6)
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(fs.W, 2.35), gridspec_kw={"wspace": 0.62})
    ks = np.array(QUERIES)
    xs = np.arange(len(ks))
    ax = axes[0]
    m_ = np.array([summ[k]["abs_err"][0] for k in QUERIES])
    ax.plot(xs, m_, marker="o", ms=3.4, color=fs.COLORS["gbdt"], lw=1.4)
    ax.set_xticks(xs); ax.set_xticklabels(ks)
    ax.set_xlabel("Pairwise preference queries"); ax.set_ylabel(r"Mean $|\hat w_i - w_i|$")
    fs.panel_label(ax, "a")
    ax = axes[1]
    fixed_all = np.concatenate(fixed["regret"])
    paired = [fs.cluster_boot(fixed_all - np.concatenate(learn[k]["regret"]), seeds_rep) for k in QUERIES]
    best = fs.cluster_boot(fixed_all - np.concatenate(oracle_w["regret"]), seeds_rep)
    m_ = np.array([v[0] for v in paired]); lo = np.array([v[1] for v in paired]); hi = np.array([v[2] for v in paired])
    for k, v in zip(QUERIES, paired):
        rows.append({"analysis": "paired_reduction_vs_fixed", "method": "gbdt", "w_model": f"k={k}",
                     "w_true": "Beta(2,2)", "top1": "", "regret": v[0], "abs_err": f"[{v[1]:.5f}, {v[2]:.5f}]"})
    rows.append({"analysis": "paired_reduction_vs_fixed", "method": "gbdt", "w_model": "true w_i",
                 "w_true": "Beta(2,2)", "top1": "", "regret": best[0], "abs_err": f"[{best[1]:.5f}, {best[2]:.5f}]"})
    ax.fill_between(xs, lo, hi, color=fs.COLORS["gbdt"], alpha=0.15, lw=0)
    ax.plot(xs, m_, marker="o", ms=3.4, color=fs.COLORS["gbdt"], lw=1.4, label="Learned weight")
    ax.axhline(best[0], color=fs.INK2, ls=":", lw=1.0, label="True weight known")
    ax.axhline(0, color=fs.AXIS, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(ks)
    ax.set_xlabel("Pairwise preference queries"); ax.set_ylabel("Regret reduction vs 50/50\n(paired)")
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y + 0.45 * (hi_y - lo_y))   # keep the legend clear of the band
    ax.legend(fontsize=6, loc="upper left")
    fs.panel_label(ax, "b")
    ax = axes[2]
    for k, mk, color in ((5, "o", fs.COLORS["gbdt"]), (20, "s", fs.COLORS["doflow"])):
        mean = np.array([v[0] for v in gain[k]]); lo = np.array([v[1] for v in gain[k]]); hi = np.array([v[2] for v in gain[k]])
        off = -0.13 if k == 5 else 0.13
        ax.errorbar(np.arange(4) + off, mean, yerr=[mean - lo, hi - mean], fmt=mk + "-", color=color, ms=3.6,
                    lw=1.2, capsize=0, label=f"{k} queries")
    ax.axhline(0, color=fs.AXIS, lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["<0.1", "0.1–0.2", "0.2–0.3", "≥0.3"])
    ax.set_xlabel(r"$|w_i - 0.5|$"); ax.set_ylabel("Regret reduction vs 50/50")
    ax.legend(fontsize=6, loc="upper left")
    fs.panel_label(ax, "c")
    fs.save(fig, out, "preference_weight_learning")

    keys = sorted({k for r in rows for k in r}, key=["analysis", "method", "w_model", "w_true", "top1", "regret",
                                                      "abs_err", "share_changed"].index)
    with open(tables / "preference_weights.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print("diag regret", np.round(np.diag(reg), 4))
    print("regret if assume 0.5, true 0 / 1:", round(reg[5, 0], 4), round(reg[5, 10], 4),
          "matched:", round(reg[0, 0], 4), round(reg[10, 10], 4))
    print("changed vs 0.5:", np.round(np.array(change) * 100, 1))
    print("fixed", {k: round(v[0], 4) for k, v in fix.items()}, "oracle", {k: round(v[0], 4) for k, v in orc.items()})
    for k in QUERIES:
        print(k, {kk: round(v[0], 4) for kk, v in summ[k].items()})
    print("paired reduction", [(k, round(v[0], 5), round(v[1], 5), round(v[2], 5)) for k, v in zip(QUERIES, paired)],
          "true", [round(x, 5) for x in best])
    for k in gain:
        print("gain", k, [round(v[0], 4) for v in gain[k]])


if __name__ == "__main__":
    main()
