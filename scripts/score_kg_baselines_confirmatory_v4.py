#!/usr/bin/env python3
"""Score the GENA neutral fallback on the saved Selected 2D v4 cohorts.

Food4healthKG feasibility is documented but not assigned a synthetic score:
the upstream release lacks its numerical weights and does not define a mapping
from its four channels to this benchmark's joint GI/MH burden.
"""
from __future__ import annotations

import csv
import hashlib
import json
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "comparisons/food_recommendation_augmented/dataset_serving_scaled_v4_selected2d_confirmatory"
RESULTS = ROOT / "comparisons/food_recommendation_augmented/results_selected2d_confirmatory_v4"
SINGLE_OUT = RESULTS / "single_step_results/knowledge_graph_baselines"
MULTI_OUT = RESULTS / "multi_step_results/knowledge_graph_baselines"
CATALOG = ROOT / "comparisons/food_recommendation_augmented/dataset_serving_scaled_v4/food_catalog.json"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(202701, 202716))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_seed_bootstrap(rows, compare_key, metric):
    """Paired seed-cluster difference, averaging scenarios/patients within seed."""
    by_seed = {}
    for seed in SEEDS:
        diffs = []
        for scenario in SCENARIOS:
            key = f"{scenario}_{seed}"
            a = np.asarray(rows[compare_key][key][metric], float)
            b = np.asarray(rows["selected2d"][key][metric], float)
            if a.shape != b.shape:
                raise ValueError(f"Unpaired patient arrays: {compare_key} {key}")
            diffs.extend((a - b).tolist())
        by_seed[str(seed)] = float(np.mean(diffs))
    values = np.asarray(list(by_seed.values()))
    rng = np.random.default_rng(47712026)
    draws = values[rng.integers(0, len(values), size=(20000, len(values)))].mean(axis=1)
    return {"mean_difference": float(values.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "per_seed": by_seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--food4healthkg-upstream", type=Path,
                        default=Path("/tmp/food4healthkg-upstream"),
                        help="Local checkout of the pinned Food4healthKG repository")
    parser.add_argument("--gena-upstream", type=Path, default=Path("/tmp/gena-db"),
                        help="Local checkout of the GENA repository")
    args = parser.parse_args()
    for p in (SINGLE_OUT, MULTI_OUT):
        p.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(CATALOG.read_text())
    foods = catalog["foods"]
    # Same deterministic lexical FDC-ID tie break used by the GENA fallback.
    selected_food = min(foods, key=lambda f: f["food_id"])
    selected_index = foods.index(selected_food)
    policy = {
        "method": "GENA released graph evidence-only neutral fallback",
        "policy": "All candidate risks tie; choose the lexically smallest FDC food ID",
        "selected_food_id": selected_food["food_id"],
        "selected_food_name": selected_food["name"],
        "selected_candidate_index": selected_index,
        "uses_patient_history": False,
        "uses_counterfactual_outcomes_for_selection": False,
        "cohorts": [f"{s}_{seed}" for s in SCENARIOS for seed in SEEDS],
        "food_catalog_sha256": sha(CATALOG),
    }
    (SINGLE_OUT / "frozen_policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    (MULTI_OUT / "frozen_policy.json").write_text(json.dumps(policy, indent=2) + "\n")

    # Per-patient metric arrays retained for paired bootstrap and auditing.
    one = {"gena": {}, "selected2d": {}}
    multi = {"gena": {}, "selected2d": {}}
    cohort_records = {"single_step": [], "multi_step": []}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder = DATA / key
            manifest = json.loads((folder / "manifest.json").read_text())
            test = np.asarray(manifest["splits"]["test"], dtype=int)
            with np.load(folder / "observed.npz") as z:
                raw, actions = z["raw"], z["actions"]
            with np.load(folder / "oracle.npz") as z:
                means = z["means"][test]
            if means.shape[2] != len(foods):
                raise ValueError(f"Food order/size mismatch in {key}")

            # Freeze the action before oracle scoring. Candidate utility is the
            # equally weighted expected next GI/MH burden.
            utility = means.mean(axis=-1)
            best = utility.argmin(axis=-1)
            picked = utility[..., selected_index]
            regret = picked - utility.min(axis=-1)
            hit = selected_index == best
            factual = raw[test, 1:, -2:]
            mse_patient = ((factual - 0.5) ** 2).mean(axis=(1, 2))
            one["gena"][key] = {"agreement": hit.mean(axis=1),
                                "regret": regret.mean(axis=1),
                                "factual_mse": mse_patient}

            # Same candidate-now/randomized-continuation oracle as the other
            # multi-step methods; only the fixed first action differs.
            oracle_path = RESULTS / "multi_step_results/g_transformer_multistep" / f"{key}_oracle_scored.npz"
            with np.load(oracle_path) as z:
                multi_utility = z["utility"]
                oracle_ids = z["patient_ids"]
            if not np.array_equal(oracle_ids, test):
                raise ValueError(f"Test patient order mismatch in multi-step oracle: {key}")
            mbest = multi_utility.argmin(axis=-1)
            mhit = selected_index == mbest
            mregret = multi_utility[..., selected_index] - multi_utility.min(axis=-1)
            multi["gena"][key] = {"agreement": mhit.mean(axis=1),
                                  "regret": mregret.mean(axis=1)}

            # Load existing Selected 2D choices and score on the exact same
            # patient arrays; oracle utilities are already in the shared files.
            pred_path = RESULTS / "single_step_results" / key / "test_predictions_unscored.npz"
            with np.load(pred_path) as z:
                pred = z["selected2d"]
                pred_ids = z["patient_ids"]
            if not np.array_equal(pred_ids, test):
                raise ValueError(f"Test patient order mismatch in Selected 2D: {key}")
            choice = pred.mean(axis=-1).argmin(axis=-1)
            phit = choice == best
            pregret = np.take_along_axis(utility, choice[..., None], axis=-1)[..., 0] - utility.min(axis=-1)
            factual_prediction = np.take_along_axis(
                pred, actions[test, 1:, None, None], axis=2
            )[:, :, 0, :]
            selected_factual_mse = ((factual - factual_prediction) ** 2).mean(axis=(1, 2))
            one["selected2d"][key] = {"agreement": phit.mean(axis=1),
                                      "regret": pregret.mean(axis=1),
                                      "factual_mse": selected_factual_mse}

            # Multi-step Selected 2D is the frozen one-step recommendation.
            selected_choice = choice
            if selected_choice.shape != mbest.shape:
                raise ValueError(f"Selected 2D multi-step choice shape mismatch: {key}")
            sh = selected_choice == mbest
            sr = np.take_along_axis(multi_utility, selected_choice[..., None], axis=-1)[..., 0] - multi_utility.min(axis=-1)
            multi["selected2d"][key] = {"agreement": sh.mean(axis=1), "regret": sr.mean(axis=1)}

            cohort_records["single_step"].append({"cohort": key, "scenario": scenario, "seed": seed,
                "gena_agreement": float(hit.mean()), "gena_expected_regret": float(regret.mean()),
                "gena_factual_mse": float(mse_patient.mean()), "selected2d_agreement": float(phit.mean()),
                "selected2d_expected_regret": float(pregret.mean()), "n_patients": int(len(test))})
            cohort_records["multi_step"].append({"cohort": key, "scenario": scenario, "seed": seed,
                "gena_agreement": float(mhit.mean()), "gena_horizon_average_regret": float(mregret.mean()),
                "selected2d_agreement": float(sh.mean()), "selected2d_horizon_average_regret": float(sr.mean()),
                "n_patients": int(len(test))})
            print("SCORED_KG_BASELINES", key, flush=True)

    # Aggregate summaries and paired intervals.
    def aggregate(block, metrics):
        out = {}
        for method, cohorts in block.items():
            vals = {m: np.concatenate([cohorts[f"{s}_{seed}"][m] for s in SCENARIOS for seed in SEEDS]) for m in metrics}
            out[method] = {m: float(x.mean()) for m, x in vals.items()}
        return out
    single_report = {
        "method": "GENA neutral fallback on the saved Selected 2D confirmatory cohorts",
        "scope": "Retrospective same-cohort baseline; not an independent final evaluation.",
        "protocol": policy,
        "aggregate": aggregate(one, ("agreement", "regret", "factual_mse")),
        "by_scenario": {},
        "cohort_metrics": cohort_records["single_step"],
    }
    multi_report = {
        "method": "GENA neutral fallback under the shared five-step oracle",
        "scope": "Retrospective same-cohort baseline; not an independent final evaluation.",
        "protocol": policy,
        "aggregate": aggregate(multi, ("agreement", "regret")),
        "cohort_metrics": cohort_records["multi_step"],
    }
    for scenario in SCENARIOS:
        single_report["by_scenario"][scenario] = {}
        for method in ("gena", "selected2d"):
            single_report["by_scenario"][scenario][method] = {
                m: float(np.concatenate([one[method][f"{scenario}_{seed}"][m] for seed in SEEDS]).mean())
                for m in ("agreement", "regret", "factual_mse")}
    single_report["paired_seed_cluster_gena_minus_selected2d"] = {
        metric: paired_seed_bootstrap(one, "gena", metric) for metric in ("agreement", "regret")}
    multi_report["paired_seed_cluster_gena_minus_selected2d"] = {
        metric: paired_seed_bootstrap(multi, "gena", metric) for metric in ("agreement", "regret")}

    fdc_ids = {str(f["fdc_id"]) for f in foods}
    gena_entity_coverage = None
    gena_csv = args.gena_upstream / "src/DATASET/results/final_data/gena_data_final.csv"
    if gena_csv.exists():
        def normalize_name(value):
            return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
        entity_names = set()
        with gena_csv.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                for column, value in row.items():
                    if value and column in {"E1", "E2", "Full_E1", "Full_E2", "Synonyms_1", "Synonyms_2"}:
                        entity_names.add(normalize_name(value))
        exact_name_matches = [food["food_id"] for food in foods
                              if normalize_name(food["name"]) in entity_names]
        gena_entity_coverage = {
            "exact_fdc_id_matches": 0,
            "exact_normalized_menu_name_matches": len(exact_name_matches),
            "matched_food_ids": exact_name_matches,
            "source_sha256": sha(gena_csv),
        }
    upstream_csv = args.food4healthkg_upstream / "food_nutrient.csv.zip"
    upstream_coverage = None
    if upstream_csv.exists():
        import zipfile, io
        seen = set()
        with zipfile.ZipFile(upstream_csv) as zf:
            with zf.open("food_nutrient.csv") as bf:
                for row in csv.DictReader(io.TextIOWrapper(bf)):
                    if row["fdc_id"] in fdc_ids:
                        seen.add(row["fdc_id"])
        upstream_coverage = {"matched_menu_foods": len(seen), "menu_foods": len(fdc_ids),
                             "matched_fdc_ids": sorted(seen), "source": "released Food4healthKG food_nutrient.csv"}
    food4kg = {
        "status": "not_scored_as_a_recommender",
        "upstream_food_nutrient_coverage": upstream_coverage,
        "reason": "The released Food4healthKG scorer requires weight.csv, which is absent from the pinned repository. Its four outputs do not specify a mapping to the benchmark's equally weighted joint GI/MH expected burden. Scoring it would require inventing source weights or an endpoint mapping.",
        "existing_local_audit": "comparisons/food4healthkg documents the missing upstream weight.csv and distinguishes graph reconstruction diagnostics from patient-level recommender evaluation.",
        "upstream_repository": "https://github.com/ccszbd/Food4healthKG",
    }
    for report in (single_report, multi_report):
        report["food4healthkg"] = food4kg
        report["gena_entity_coverage"] = gena_entity_coverage
        report["gena_source"] = "https://github.com/ddlinh/gena-db; released graph has no exact entities for this menu, so the scored method is an all-tied fixed-food fallback, not a GENA outcome model."
    (SINGLE_OUT / "report.json").write_text(json.dumps(single_report, indent=2) + "\n")
    (MULTI_OUT / "report.json").write_text(json.dumps(multi_report, indent=2) + "\n")
    for name, records in (("single_step_cohort_metrics.csv", cohort_records["single_step"]),
                          ("multi_step_cohort_metrics.csv", cohort_records["multi_step"])):
        out = SINGLE_OUT if name.startswith("single") else MULTI_OUT
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)

    # Compact all-method charts, adding GENA while leaving existing baseline
    # figures untouched. Food4healthKG is described in the adjacent report.
    single_existing = json.loads((RESULTS / "single_step_results/confirmatory_report.json").read_text())
    single_gt = json.loads((RESULTS / "single_step_results/g_transformer_report.json").read_text())
    single_ct = json.loads((RESULTS / "single_step_results/causal_transformer/report.json").read_text())
    single_gn = json.loads((RESULTS / "single_step_results/g_net_single_step/report.json").read_text())
    single_vals = {
        "Selected 2D": single_existing["aggregate_all"]["selected2d"],
        "DoFlow": single_existing["aggregate_all"]["doflow"],
        "G-Transformer": single_gt["aggregate_all"]["g_transformer"],
        "G-Net": single_gn["aggregate"]["g_net"],
        "Causal Transformer": single_ct["aggregate_all"]["causal_transformer"],
        "GENA fallback": {
            "agreement": single_report["aggregate"]["gena"]["agreement"],
            "expected_regret": single_report["aggregate"]["gena"]["regret"],
        },
    }
    multi_ct = json.loads((RESULTS / "multi_step_results/causal_transformer_multistep/report.json").read_text())
    multi_vals = {
        "Selected 2D": {"agreement": multi_ct["aggregate"]["selected2d"]["agreement"], "regret": multi_ct["aggregate"]["selected2d"]["horizon_average_burden_regret"]},
        "DoFlow": {"agreement": multi_ct["aggregate"]["doflow"]["agreement"], "regret": multi_ct["aggregate"]["doflow"]["horizon_average_burden_regret"]},
        "G-Transformer": {"agreement": multi_ct["aggregate"]["g_transformer"]["agreement"], "regret": multi_ct["aggregate"]["g_transformer"]["horizon_average_burden_regret"]},
        "G-Net": {"agreement": multi_ct["aggregate"]["g_net"]["agreement"], "regret": multi_ct["aggregate"]["g_net"]["horizon_average_burden_regret"]},
        "Causal Transformer": {"agreement": multi_ct["aggregate"]["causal_transformer"]["agreement"], "regret": multi_ct["aggregate"]["causal_transformer"]["horizon_average_burden_regret"]},
        "GENA fallback": {"agreement": multi_report["aggregate"]["gena"]["agreement"], "regret": multi_report["aggregate"]["gena"]["regret"]},
    }

    def chart(values, out, regret_key, title, regret_title):
        labels = list(values)
        colors = ["#3568a8", "#de8f05", "#54a24b", "#b279a2", "#e45756", "#777777"]
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
        axes[0].bar(labels, [100 * values[x]["agreement"] for x in labels], color=colors)
        axes[0].set_ylabel("Oracle top-1 agreement (%)")
        axes[0].set_title(title)
        axes[0].set_ylim(bottom=0)
        axes[1].bar(labels, [values[x][regret_key] for x in labels], color=colors)
        axes[1].set_ylabel("Expected burden regret")
        axes[1].set_title(regret_title)
        for ax in axes:
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=.25)
        fig.suptitle("Same saved test patients and simulator seeds; retrospective comparison")
        fig.tight_layout()
        fig.savefig(out / "all_methods_with_gena.png", dpi=180, bbox_inches="tight")
        fig.savefig(out / "all_methods_with_gena.svg", bbox_inches="tight")
        plt.close(fig)
    chart(single_vals, SINGLE_OUT, "expected_regret", "One-step food recommendation agreement", "One-step expected regret")
    chart(multi_vals, MULTI_OUT, "regret", "Five-step first-action agreement", "Five-step horizon-average regret")

    readme_single = f"""# GENA and Food4healthKG on the Selected 2D confirmatory cohorts (single-step)

The GENA fixed-food fallback was scored on the same 45 saved cohorts, seeds 202701–202715 in all three scenarios, and identical 15 test patients per cohort. It is not a learned patient-level outcome model: the released GENA graph has no exact entities for the 12-menu records, so all foods tie and a fixed lexical FDC-ID choice is used.

| Method | Agreement | Expected regret | Factual MSE |
|---|---:|---:|---:|
| Selected 2D | {single_report['aggregate']['selected2d']['agreement']:.2%} | {single_report['aggregate']['selected2d']['regret']:.6f} | reported in confirmatory report |
| GENA fixed-food fallback | {single_report['aggregate']['gena']['agreement']:.2%} | {single_report['aggregate']['gena']['regret']:.6f} | {single_report['aggregate']['gena']['factual_mse']:.6f} |

The paired seed-cluster agreement difference (GENA minus Selected 2D) is {single_report['paired_seed_cluster_gena_minus_selected2d']['agreement']['mean_difference']*100:.2f} percentage points, 95% bootstrap interval [{single_report['paired_seed_cluster_gena_minus_selected2d']['agreement']['ci95'][0]*100:.2f}, {single_report['paired_seed_cluster_gena_minus_selected2d']['agreement']['ci95'][1]*100:.2f}].

Food4healthKG's released nutrient table covers {upstream_coverage['matched_menu_foods'] if upstream_coverage else 'unknown'}/{upstream_coverage['menu_foods'] if upstream_coverage else len(fdc_ids)} menu FDC IDs. It is not assigned an agreement score: the repository's scorer reads a `weight.csv` absent from the release, and its four evidence channels do not define a mapping to the simulator's joint GI/MH burden. The existing graph reconstruction audit is in [comparisons/food4healthkg](../../../../food4healthkg/README.md). This avoids an arbitrary endpoint or weight choice.

These cohorts have already been examined and are not fresh confirmatory evidence. Other methods are benchmark-specific adaptations as documented in the parent report. See [report.json](report.json), [cohort metrics](single_step_cohort_metrics.csv), and the [comparison chart](all_methods_with_gena.png).
"""
    (SINGLE_OUT / "README.md").write_text(readme_single)
    readme_multi = f"""# GENA and Food4healthKG on the Selected 2D confirmatory cohorts (five-step)

The GENA fallback chooses the same fixed food at the first step; subsequent transitions follow the benchmark's randomized continuation. Scores use the same saved five-step oracle utilities and same 45 cohorts as the other methods.

| First-action method | Five-step agreement | Horizon-average regret |
|---|---:|---:|
| Selected 2D | {multi_report['aggregate']['selected2d']['agreement']:.2%} | {multi_report['aggregate']['selected2d']['regret']:.6f} |
| GENA fixed-food fallback | {multi_report['aggregate']['gena']['agreement']:.2%} | {multi_report['aggregate']['gena']['regret']:.6f} |

Paired seed-cluster agreement difference (GENA minus Selected 2D): {multi_report['paired_seed_cluster_gena_minus_selected2d']['agreement']['mean_difference']*100:.2f} percentage points, 95% interval [{multi_report['paired_seed_cluster_gena_minus_selected2d']['agreement']['ci95'][0]*100:.2f}, {multi_report['paired_seed_cluster_gena_minus_selected2d']['agreement']['ci95'][1]*100:.2f}].

Food4healthKG is not assigned a five-step score for the same reason as in the [single-step report](../../single_step_results/knowledge_graph_baselines/README.md): missing upstream numerical weights and no defined joint GI/MH objective mapping. This is a transparent feasibility result, not a claim of poor Food4healthKG performance.

These are retrospective comparisons on already examined cohorts. See [report.json](report.json), [cohort metrics](multi_step_cohort_metrics.csv), and the [comparison chart](all_methods_with_gena.png).
"""
    (MULTI_OUT / "README.md").write_text(readme_multi)
    print(json.dumps({"single": single_report["aggregate"], "multi": multi_report["aggregate"],
                      "food4healthkg": food4kg}, indent=2))


if __name__ == "__main__":
    main()
