# Six-week MH-sensitive intervention benchmark (v1)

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

## Files and reproduction

- [build.py](build.py) generates three 100-patient seed cohorts using the original corrected_v2 patient IDs and 70/15/15 split assignments. Each seed directory contains `observed.npz` with randomized assigned strategy and six weekly noisy outcomes, plus separate `train_oracle.npz`, `validation_oracle.npz`, and `test_oracle.npz` with exact counterfactual GI, direct MH, mediated MH, and utility trajectories.
- [verify.py](verify.py) checks split disjointness, file shapes and bounds, utility and pathway decomposition, the direct-path negative control, and diagnostic counts.
- [dataset](dataset) is generated output. It is separate from corrected_v2 and should be treated as synthetic, privileged-oracle benchmark data.
- [matched_model_audit_2026_10_06](matched_model_audit_2026_10_06) records a [six-week task-adapter run](matched_model_audit_2026_10_06/six_week_models/results.json). Its DoFlow wrapper and Food4HealthKG-style arm-average scorer change the original architectures beyond the shared recommender, so their results are **withdrawn from the requested unchanged-architecture comparison**. The [input compatibility audit](matched_model_audit_2026_10_06/unmodified_comparators_2026_10_06/compatibility_audit.json) records why the original food models cannot train directly on this three-strategy dataset. The [corrected_v2 frozen-output replay](matched_model_audit_2026_10_06/unmodified_comparators_2026_10_06/README.md) remains a separate historical comparison, not a result on this dataset.
- A [model-specific data adapter report](matched_model_audit_2026_10_06/per_model_data_adapters/README.md) now uses the six-week baseline, assigned strategy, and weekly outcomes for GBDT and the existing DoFlow architecture. Food4HealthKG is marked not scoreable because its graph cannot assign valid scores to these three strategies. [Results and chart](matched_model_audit_2026_10_06/per_model_data_adapters/results.json).

From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniforge3/envs/gbdt/bin/python comparisons/mh_sensitive_six_week/build.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniforge3/envs/gbdt/bin/python comparisons/mh_sensitive_six_week/verify.py
```

The meaningful next validation is against independently observed multiweek GI and depression outcomes under these specific interventions. Until then, the 9% oracle-change rate is a transparent property of this synthetic hypothesis, not an empirical estimate of how often MH should change clinical recommendations.
