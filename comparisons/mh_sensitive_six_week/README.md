# Six-week MH-sensitive intervention benchmark (v1)

Clinical source claims and the boundary between literature-calibrated values and synthetic assumptions are itemized in [clinical_evidence_audit.md](clinical_evidence_audit.md). The trial literature anchors group-level outcomes; it does not make this patient-level counterfactual benchmark a clinical dataset.

This is a **separate exploratory synthetic benchmark**. It does not change corrected_v2, its one-serving oracle, its patient splits, or its reported model results. The decision is which **one initial six-week strategy** to offer: usual care, a low-FODMAP diet program, or daily *Bifidobacterium longum* NCC3001. Combination care is outside this first-strategy comparison; the benchmark makes no claim that a combination would be inferior.

The primary oracle minimizes the mean of daily `0.60 × (GI/500) + 0.40 × (HADS-D/21)` during days 1–42. GI is an IBS-SSS-scale **proxy**, not a measured IBS-SSS; MH is a HADS-D-scale **proxy**, not a measured HADS score. The final-week mean (days 36–42) is a secondary objective. The 0.60/0.40 weights inherit the corrected_v2 engineering preference, rather than a patient-elicited utility scale.

## Evidence and transport assumptions

- A [four-week randomized low-FODMAP versus sham-diet trial](https://www.sciencedirect.com/science/article/pii/S001650851735744X) reported week-four mean IBS-SSS scores of 173 versus 224. The benchmark uses the 51-point contrast on the 0–500 scale as the **mean** day-28 GI benefit. It does not interpret this as a single-serving effect.
- A [six-week randomized placebo-controlled pilot of *B. longum* NCC3001](https://pubmed.ncbi.nlm.nih.gov/28483500/) reported a ≥2-point HADS-D improvement in 14/22 active versus 7/22 placebo patients, without a significant IBS symptom effect. The benchmark uses the **7/22 excess response probability** and the **minimum two-point threshold** for responders. This is a conservative numerical construction, not an identified individual treatment-effect distribution. The pilot is small, baseline depression differed between groups, and its findings have been [criticized as fragile](https://pubmed.ncbi.nlm.nih.gov/29352957/).
- Low-FODMAP GI benefit varies with the existing corrected_v2 nonnegative FODMAP sensitivity and null-responder flag. One scale is fitted using **training patients only** in each seed so the mean day-28 benefit after the severity floor is exactly 51/500. Transporting a single-food simulator parameter to a six-week diet response is an explicit assumption.
- The probiotic's independent MH response is sampled independently of GI sensitivity. The response covariance is unknown. Low-FODMAP direct MH and probiotic direct GI effects are zero in the primary scenario because the cited trials do not identify those paths; zero is an assumption, not evidence of no effect.
- The GI→MH mediated path is separately coded as `0.05 × ΔGI` on the normalized HADS-D scale. This coefficient is **unsupported by the cited trials**. Diagnostics include 0 and 0.10 sensitivity values. The daily onset curves and observation noise are also assumptions. See [protocol.json](protocol.json) for all values and provenance.

Combining contrasts from different populations and trials does not establish comparative clinical effectiveness of these three strategies. The benchmark tests whether a model can handle a scientifically motivated *hypothesis* of an independent MH pathway, with its uncertainty visible. It is not treatment guidance or a clinical validation.

Other multiweek diet exposures are candidates for a later version. A [six-week Mediterranean-diet pilot in IBS](https://onlinelibrary.wiley.com/doi/10.1111/apt.17791) reported improved HADS anxiety and depression versus habitual diet, but a [larger six-week Mediterranean-diet trial](https://pubmed.ncbi.nlm.nih.gov/41144975/) found no statistically significant between-group mood difference. A [four-week low-FODMAP trial](https://pubmed.ncbi.nlm.nih.gov/28668539/) reported anxiety improvement, but it does not identify a GI-independent depression effect. Those results motivate measuring diet and MH together; they do not establish a numerical direct MH coefficient for each corrected_v2 food or a reliable Mediterranean-versus-low-FODMAP mood contrast. This v1 therefore uses the strain-specific probiotic pilot for its independent HADS-D path and exposes the pilot's uncertainty.

## Frozen oracle diagnostics

The primary six-week cumulative objective changes the GI-only oracle choice on **27/300 patients (9.0%)**, including **11/300 (3.7%) strict GI–MH tradeoffs** where the joint choice sacrifices positive GI benefit for larger MH benefit. The other 16 changes resolve GI ties, including inherited GI null responders. These counts emerged from the prespecified trial contrasts, inherited response heterogeneity, and one fixed random seed per fold; no effect, weight, or patient sample was adjusted to obtain a target flip rate.

| Fold, three seeds | Patients | MH changes joint choice | Strict GI–MH tradeoffs |
| --- | ---: | ---: | ---: |
| Train | 210 | 18 (8.6%) | 7 (3.3%) |
| Validation | 45 | 4 (8.9%) | 1 (2.2%) |
| Held-out test | 45 | 5 (11.1%) | 3 (6.7%) |
| Total | 300 | 27 (9.0%) | 11 (3.7%) |

For the final-week objective, MH changes **33/300 (11.0%)** choices, including **17/300 (5.7%)** strict tradeoffs. For the primary cumulative objective, all 27 changes disappear when the direct probiotic→MH path is removed; all 27 remain when the assumed GI→MH mediated path is removed. With the mediation coefficient set to 0, 0.05, or 0.10, the cumulative changes are respectively 27, 27, and 26 patients, with 11, 11, and 10 strict tradeoffs. The final-week changes are respectively 35, 33, and 31. This sensitivity does not validate the unsupported mediation value, but shows that the primary recommendation signal comes from the independent MH path.

The observed six-week mean GI benefit for the low-FODMAP arm is about 0.070 on the normalized 0–1 GI proxy across seeds; the six-week mean direct MH benefit for the probiotic arm is about 0.016 on the normalized HADS-D proxy. The lower GI mean versus the 51/500 day-28 contrast follows from averaging early weeks before the effect reaches its assumed plateau. Full seed/fold metrics, component sizes, and both objectives are in [oracle_diagnostics.json](dataset/oracle_diagnostics.json).

## Response-heterogeneity sensitivity benchmarks

The original [dataset](dataset) remains unchanged as the **no-predictive negative control**. Separate datasets in [dataset_response_heterogeneity](dataset_response_heterogeneity) add two prespecified synthetic response assumptions. Weak and moderate response probabilities depend on a low-dimensional score from baseline depressed mood, stress, and sleep hours. Their coefficients are fixed in [response_heterogeneity_protocol.json](response_heterogeneity_protocol.json), before recommender training; the relationship is explicitly synthetic and has no established patient-level evidence for NCC3001. Each seed's intercept is calibrated from covariates only so expected response prevalence remains 7/22. Responders retain the same minimum 2-point HADS-D effect and onset. Bernoulli outcome draws remain stochastic. GI effects, mediation, observed assignments, and split memberships are preserved.

| Scenario | Realized responders / 300 | Train-fold OOF baseline-feature responder AUC | Train MH changes / strict | Validation MH changes / strict | Test MH changes / strict |
| --- | ---: | ---: | ---: | ---: | ---: |
| No predictive heterogeneity | 96 (32.0%) | 0.469 | 18 / 7 | 4 / 1 | 5 / 3 |
| Weak (logit slope 0.35) | 98 (32.7%) | 0.541 | 24 / 8 | 3 / 0 | 6 / 3 |
| Moderate (logit slope 0.90) | 95 (31.7%) | 0.689 | 13 / 4 | 4 / 1 | 4 / 1 |

The OOF AUC is measured before recommender training. The prespecified moderate scenario introduces learnable but noisy baseline signal; it is not a medically validated predictor. See [pre-recommender verification](dataset_response_heterogeneity/pre_recommender_verification.json) and [AUC chart](dataset_response_heterogeneity/pre_recommender_responder_auc.png). `build_response_heterogeneity.py` regenerates the scenarios; `verify_response_heterogeneity.py` checks that the independent control is byte-identical, split membership and existing GI/mediated effects are unchanged, and subgroup oracle counts are recomputed.

The same native personalized GBDT and native DoFlow runner were then trained on all three scenarios with the same settings per model. GBDT includes arm-by-time-zero interactions with 20 baseline features; it does **not** include exposure or symptom history. It is not the separate joint-nonlinear spline adapter. DoFlow uses its original RNN/CNF core and Adapter, but its current input interface receives only baseline GI/HADS and assigned strategy, not GBDT's additional 20 features. GENA uses the unchanged graph as a neutral-evidence fallback and recommends NCC3001 for every patient. The Food4HealthKG compatibility audit is N/A in every scenario: the released graph/model cannot validly score these three intervention strategies on the six-week GI/MH target. The 45-person test evaluations are descriptive and were not used to choose response coefficients or alter any split.

| Scenario | Model | Exact | Tie-optimal | Mean regret |
| --- | --- | ---: | ---: | ---: |
| No predictive | Personalized GBDT | 66.7% | 77.8% | 0.01025 |
| No predictive | DoFlow | 51.1% | 62.2% | 0.02013 |
| No predictive | GENA neutral graph policy | 11.1% | 22.2% | 0.03920 |
| Weak | Personalized GBDT | 57.8% | 66.7% | 0.01339 |
| Weak | DoFlow | 71.1% | 80.0% | 0.00696 |
| Weak | GENA neutral graph policy | 13.3% | 22.2% | 0.03892 |
| Moderate | Personalized GBDT | 66.7% | 75.6% | 0.00973 |
| Moderate | DoFlow | 57.8% | 66.7% | 0.02035 |
| Moderate | GENA neutral graph policy | 8.9% | 17.8% | 0.03963 |

Subgroup counts are small, and these test results do not select a preferred response scenario or model. The pooled metrics, per-strategy recall, subgroup accuracy/regret, model details, and Food4HealthKG N/A status are in [all-model comparison.json](matched_model_audit_2026_10_06/six_week_models/all_model_response_heterogeneity_comparison.json), with the [comparison chart](matched_model_audit_2026_10_06/six_week_models/all_model_response_heterogeneity_comparison.png). GBDT-only results are in [comparison.json](matched_model_audit_2026_10_06/six_week_models/response_heterogeneity_gbdt/comparison.json).

## GBDT architecture/history sweep

All four settings were freshly trained on the unchanged no-predictive, weak, and moderate datasets using each scenario's fixed split: native personalized GBDT with time-zero interactions, that model plus symptom history, plus symptom and mapped exposure history, and the separate joint nonlinear spline adapter. The native-model ablations share the same baseline and 20 time-zero phenotype-by-strategy interactions. The spline adapter uses training and validation oracle information, so it is an oracle-assisted diagnostic rather than a factual-only comparison.

| Scenario | Native GBDT | + symptom history | + symptom and exposure history | Joint spline, guarded | Joint spline, active diagnostic |
| --- | ---: | ---: | ---: | ---: | ---: |
| No-predictive exact accuracy | 66.7% | 66.7% | 66.7% | 11.1% | 77.8% |
| Weak exact accuracy | 57.8% | 57.8% | 60.0% | 13.3% | 77.8% |
| Moderate exact accuracy | 66.7% | 66.7% | 66.7% | 8.9% | 82.2% |
| No-predictive regret | 0.010245 | 0.010245 | 0.009296 | 0.039195 | 0.001496 |
| Weak regret | 0.013385 | 0.013385 | 0.012142 | 0.038919 | 0.002087 |
| Moderate regret | 0.009732 | 0.009732 | 0.009732 | 0.039632 | 0.001500 |

Across 135 held-out scenario-patient cases, the factual-only native setting with symptom plus mapped exposure history had the best observed aggregate exact accuracy (64.4% versus 63.7% for baseline and symptom-only) and lower average regret (0.01039 versus 0.01112). Its validation factual rollout MSE was also lower in all three scenarios. This is a small descriptive difference: balanced strategy accuracy averaged 31.5% versus 33.1% for baseline, and MH-driven/strict-tradeoff accuracy did not improve. Thus the exposure-history setting is the best overall-utility version in this sweep, but it has not demonstrated better minority-strategy personalization. The spline active diagnostic scores higher but is excluded from that choice because of oracle-assisted fitting/selection; its guardrail-selected version falls back to equal-arm persistence and performs poorly.

Chart: [GBDT-only settings across scenarios](matched_model_audit_2026_10_06/six_week_models/response_heterogeneity_gbdt_sweep/gbdt_settings_across_scenarios.png). Full metrics, strategy counts, recall, subgroup results, validation errors, and selection limitations are in [comparison.json](matched_model_audit_2026_10_06/six_week_models/response_heterogeneity_gbdt_sweep/comparison.json). The [clinical evidence audit](clinical_evidence_audit.md) documents why the values remain a literature-calibrated synthetic simulation; no values were changed, so the prior DoFlow and GENA runs still use the same dataset contents.

## Files and reproduction

- [build.py](build.py) generates three 100-patient seed cohorts using the original corrected_v2 patient IDs and 70/15/15 split assignments. Each seed directory contains `observed.npz` with randomized assigned strategy and six weekly noisy outcomes, plus separate `train_oracle.npz`, `validation_oracle.npz`, and `test_oracle.npz` with exact counterfactual GI, direct MH, mediated MH, and utility trajectories.
- [verify.py](verify.py) checks split disjointness, file shapes and bounds, utility and pathway decomposition, the direct-path negative control, and diagnostic counts.
- [response_heterogeneity_protocol.json](response_heterogeneity_protocol.json), [build_response_heterogeneity.py](build_response_heterogeneity.py), and [verify_response_heterogeneity.py](verify_response_heterogeneity.py) define and validate the separate no-predictive, weak, and moderate responder scenarios.
- [dataset](dataset) is generated output. It is separate from corrected_v2 and should be treated as synthetic, privileged-oracle benchmark data.
- [matched_model_audit_2026_10_06](matched_model_audit_2026_10_06) records a [six-week task-adapter run](matched_model_audit_2026_10_06/six_week_models/results.json). Its DoFlow wrapper and Food4HealthKG-style arm-average scorer change the original architectures beyond the shared recommender, so their results are **withdrawn from the requested unchanged-architecture comparison**. The [input compatibility audit](matched_model_audit_2026_10_06/unmodified_comparators_2026_10_06/compatibility_audit.json) records why the original food models cannot train directly on this three-strategy dataset. The [corrected_v2 frozen-output replay](matched_model_audit_2026_10_06/unmodified_comparators_2026_10_06/README.md) remains a separate historical comparison, not a result on this dataset.
- A [model-specific data adapter report](matched_model_audit_2026_10_06/per_model_data_adapters/README.md) now uses the six-week baseline, assigned strategy, and weekly outcomes for GBDT and the existing DoFlow architecture. Food4HealthKG is marked not scoreable because its graph cannot assign valid scores to these three strategies. [Results and chart](matched_model_audit_2026_10_06/per_model_data_adapters/results.json).

From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniforge3/envs/gbdt/bin/python comparisons/mh_sensitive_six_week/build.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniforge3/envs/gbdt/bin/python comparisons/mh_sensitive_six_week/verify.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniforge3/envs/gbdt/bin/python comparisons/mh_sensitive_six_week/matched_model_audit_2026_10_06/run_gbdt_architecture_sweep.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniforge3/envs/recurse_env/bin/python comparisons/mh_sensitive_six_week/matched_model_audit_2026_10_06/report_gbdt_architecture_sweep.py
```

The meaningful next validation is against independently observed multiweek GI and depression outcomes under these specific interventions. Until then, the 9% oracle-change rate is a transparent property of this synthetic hypothesis, not an empirical estimate of how often MH should change clinical recommendations.
