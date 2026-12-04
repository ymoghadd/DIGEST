# DIGEST paper analyses

Scripts that produce every result, table and figure reported for DIGEST on the
nutrition/FODMAP v5 benchmark (45 cohorts = 15 seeds x 3 scenarios, 1,000
patients each, 700/150/150 split). They use the paper's 195-feature model,
`src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py`, which is loaded
by file path from `REPO_ROOT`. The cohorts are produced by
`scripts/generate_nutrition_fodmap_v5.py`.

Run every script from the repository root with `python -P -E script.py ...`. The
usage line at the top of each file lists its arguments. In the commands below:

- `DATA`: the dataset folder, containing `food_catalog.json` and one folder per cohort
- `RES`: the results folder
- `.`: the repository root

All fitting and model selection use factual outcomes only. Each script opens a
cohort's `oracle.npz` only after it has saved all of that cohort's test
predictions.

## Pipeline

| Step | Script | Produces |
|---|---|---|
| 1 | `digest_fit.py DATA RES .` | DIGEST predictions and the selected penalties (`frozen_selection.json`) for every cohort |
| 2 | `import_per_decision_exports.py EXPORTS DATA RES` | Neural-baseline (DoFlow, G-Transformer, G-Net, Causal Transformer) test and validation predictions, converted from their per-decision CSV exports |
| 3 | `main_results_compute.py DATA RES . scores.npz` | Per-decision top-1/3/5 agreement, regret and factual MSE for all methods, and the same-fit population-only arm |
| 4 | `main_figures.py scores.npz ablation.npz OUT` | Main comparison, scenario, oracle-margin and paired-difference figures and tables (seed-cluster bootstrap, 10,000 draws) |
| 5 | `pruned_ablation_compute.py` / `pruned_ablation_figures.py` | Refitted component ablations |
| 6 | `alternatives_compute.py DATA RES . alternatives.npz` | Per-food patient layer, and each neural baseline with DIGEST's patient layer |
| 7 | `preference_weights.py DATA RES OUT` | GI/MH weight sensitivity, and per-patient weights learned from pairwise preference questions |
| 8 | `robustness_compute.py` / `robustness_figures.py` | Performance by severity, decision confidence and leverage; split-conformal and leverage-scaled interval coverage; performance by decision index |
| 9 | `coldstart_compute.py` / `coldstart_figures.py` | Similar-patient and learned cold-start priors |
| 10 | `learning_curve_compute.py` / `learning_curve_figure.py` | Performance over 10 to 700 training patients per cohort |
| 11 | `explain_compute.py` / `explain_figures.py` / `explain_report_figures.py` | Exact closed-form Shapley attributions (checked against brute force and the `shap` library), contrastive explanations, and the LIME comparison |
| 12 | `data_distribution_figures.py`, `dataset_stats.py`, `gallery_figures.py` | Dataset distributions and statistics, and additional result views |
| - | `worked_example.py` | Numbers for the worked examples on a reduced menu (no data needed) |

`figstyle.py` holds the shared figure style and the seed-cluster bootstrap
helper.

## Requirements

numpy, pandas, matplotlib and scipy. `explain_compute.py` also needs `shap`
and `lime`.
