# Frozen competitor replay with one common recommender

This folder compares the three **unchanged corrected_v2 prediction systems**, with only their saved scores passed to the common recommender. It reuses the frozen GBDT and DoFlow predictions and Food4HealthKG graph scores, reapplies the already frozen selection rule, and verifies that every recomputed recommendation matches the [original common-recommender run](../../../joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/runs/fair_common_target_recommender_2026_10_05/). It does not retrain a predictor, change any model architecture, or edit the graph. [Sources: [replay code](../replay_baseline.py), [frozen policy](../../../joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/runs/fair_common_target_recommender_2026_10_05/all_recommenders_frozen.json), [report code](../report_unmodified_comparators.py), and [replay verification](../replay_results.json).]

| Frozen corrected_v2 predictor | Exact Top-1, 540 decisions | Mean regret |
| --- | ---: | ---: |
| GBDT nonlinear | 60.74% | 0.001715 |
| DoFlow | 57.78% | 0.003284 |
| Food4HealthKG reconstructed graph scorer | 46.85% | 0.010303 |

All three rows use the exact same [shared recommender function](../../../joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/shared_recommender.py) and frozen role settings. Source hashes, all seed results, and saved-choice equality checks are in [the replay record](../replay_results.json); the summary here is in [results.json](results.json). Food4HealthKG remains the repository's existing reconstructed graph scorer, not an exact reproduction of every unpublished upstream weight. [Sources: [reference protocol](../../../joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/runs/fair_common_target_recommender_2026_10_05/protocol.json) and [reference README](../../../joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/runs/fair_common_target_recommender_2026_10_05/README.md).]

The 60.74% GBDT figure above and the previously reported 77.78% answer **different questions**. The former is the frozen original-task GBDT on 540 corrected_v2 food decisions; the latter is a separately trained six-week GBDT adapter on 45 strategy decisions. The adapter result is excluded from this chart and from the unmodified-model comparison. [Sources: [corrected_v2 replay](../replay_results.json), [separate adapter results](../six_week_models/results.json), and [chart code](../report_unmodified_comparators.py).]

**None of the three unmodified models has a valid result on the new six-week dataset**: corrected_v2 asks for one of 42 foods at each next-day decision, whereas the new dataset asks for one of three six-week strategies with IBS-SSS/HADS-D proxy outcomes. The food graph also has no strain-specific probiotic strategy score. Producing a number for any untouched predictor would require a new input/target adapter, which this run deliberately does not introduce. The previously reported six-week GBDT, DoFlow, and graph-score numbers belong to [adapted exploratory models](../README.md#adapted-six-week-model-experiment) and are excluded from this comparison. [Sources: [original prediction/recommender interfaces](../../../joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/run_fair_target_recommender.py), [six-week protocol](../../protocol.json), and [compatibility report](../README.md#why-the-frozen-food-models-cannot-be-scored-directly).]

Updated charts: [corrected_v2 Top-1 and regret](corrected_v2_shared_recommender.png) and [six-week result availability](six_week_coverage.png). Both also have SVG versions. They are generated from [report_unmodified_comparators.py](../report_unmodified_comparators.py). This result remains retrospective and exploratory because the corrected_v2 test patients had been examined previously and GBDT had a larger historical predictor search budget. [Source: [reference limitations](../../../joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/runs/fair_common_target_recommender_2026_10_05/README.md).]

Reproduce from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniforge3/envs/gbdt/bin/python comparisons/mh_sensitive_six_week/matched_model_audit_2026_10_06/replay_baseline.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniforge3/envs/gbdt/bin/python comparisons/mh_sensitive_six_week/matched_model_audit_2026_10_06/report_unmodified_comparators.py
```
