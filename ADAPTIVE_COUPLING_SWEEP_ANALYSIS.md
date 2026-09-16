# Flaredown Adaptive Coupling Weight Sweep

## Scope

This analysis covers:

- `/home/ubuntu/data/flaredown/adaptive_weight_sweep_w0.01`
- `/home/ubuntu/data/flaredown/adaptive_weight_sweep_w0.03`
- `/home/ubuntu/data/flaredown/adaptive_weight_sweep_w0.05`
- `/home/ubuntu/data/flaredown/adaptive_weight_sweep_w0.1`

Each sweep contains 16 horizon-2 adaptive runs: four deadzones (`0.0`, `0.025`,
`0.05`, `0.1`), two direction scales (`4.0`, `8.0`), and two auxiliary
regression weights (`0.0`, `0.05`). All use 70/20/10 train/validation/test
patients and 680/172/256 transitions.

The generated `exports/` files are empty because the exporter expects a matched
`none` variant under each sweep root, while these roots contain only
`adaptive`. The tables below were calculated from the 64 raw `summary.json` and
`best_model.json` files.

## Test predictive performance

Values are mean ± population standard deviation across the 16 settings.

| Adaptive weight | GI AUC | MH AUC | GI PR | MH PR | GI Brier | MH Brier | GI ECE | MH ECE | GI burden MAE | MH burden MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.632880 ± 0.000014 | 0.375138 ± 0.000274 | 0.410329 ± 0.000033 | 0.615975 ± 0.000104 | 0.060414 ± 0.000000 | 0.086799 ± 0.000004 | 0.141475 ± 0.000000 | 0.157799 ± 0.000056 | 0.232848 ± 0.000000 | 0.236851 ± 0.000352 |
| 0.03 | 0.632773 ± 0.000052 | 0.374938 ± 0.000823 | 0.410011 ± 0.000196 | 0.615873 ± 0.000304 | 0.060446 ± 0.000064 | 0.086775 ± 0.000031 | 0.141511 ± 0.000079 | 0.157723 ± 0.000132 | 0.232864 ± 0.000040 | 0.236923 ± 0.000240 |
| 0.05 | 0.632691 ± 0.000047 | 0.374758 ± 0.000893 | 0.410104 ± 0.000336 | 0.615936 ± 0.000314 | 0.060476 ± 0.000084 | 0.086754 ± 0.000041 | 0.141547 ± 0.000103 | 0.157654 ± 0.000153 | 0.232881 ± 0.000052 | 0.236981 ± 0.000185 |
| 0.10 | 0.632756 ± 0.000049 | 0.373849 ± 0.000558 | 0.410595 ± 0.000279 | 0.616125 ± 0.000348 | 0.060610 ± 0.000063 | 0.086682 ± 0.000030 | 0.141707 ± 0.000077 | 0.157440 ± 0.000109 | 0.232959 ± 0.000039 | 0.237148 ± 0.000168 |

From weight 0.01 to 0.10, GI AUC changes by -0.00012 and MH AUC by -0.00129.
GI Brier worsens by 0.00020, MH Brier improves by 0.00012, and both burden MAEs
worsen slightly. These changes are too small to justify an adaptive weight,
especially with only 10 test patients and no repeated patient splits.

## Coupling diagnostics and gate magnitude

| Adaptive weight | Test coupling AUC range | Test coupling Spearman range | Mean reverse Spearman | Mean GI→MH gate-weight L2 | Mean MH→GI gate-weight L2 |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.279–0.722 | -0.411–0.410 | -0.275 | 0.0425 | 0.0286 |
| 0.03 | 0.285–0.717 | -0.400–0.403 | -0.271 | 0.1158 | 0.0792 |
| 0.05 | 0.288–0.714 | -0.391–0.394 | -0.267 | 0.1762 | 0.1227 |
| 0.10 | 0.298–0.704 | -0.372–0.375 | -0.256 | 0.2853 | 0.2076 |

Gate parameter norms grow monotonically with the adaptive loss weight, but
predictive metrics remain effectively unchanged. The gate objective moves its
own parameters without creating useful predictive capacity.

The coupling diagnostic is highly sensitive to deadzone, direction scale, and
auxiliary regression settings. A single weight can produce either negative or
positive coupling Spearman while AUC, Brier, and burden MAE barely move. The
diagnostic is therefore measuring the auxiliary construction more strongly than
incremental predictive value.

## Comparison with fixed-direction runs

| Variant | Test GI AUC | Test MH AUC | GI Brier | MH Brier | GI burden MAE | MH burden MAE | GI→MH coupling AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.633382 | 0.373203 | 0.060633 | 0.086589 | 0.232945 | 0.237264 | 0.500000 |
| `mh_to_gi` | 0.634698 | 0.364890 | 0.064736 | 0.085242 | 0.236726 | 0.240726 | 0.500000 |
| `both` | 0.632427 | 0.378729 | 0.060200 | 0.087162 | 0.232667 | 0.235738 | 0.714793 |
| Adaptive 0.01 mean | 0.632880 | 0.375138 | 0.060414 | 0.086799 | 0.232848 | 0.236851 | 0.542670 |
| Adaptive 0.03 mean | 0.632773 | 0.374938 | 0.060446 | 0.086775 | 0.232864 | 0.236923 | 0.542311 |
| Adaptive 0.05 mean | 0.632691 | 0.374758 | 0.060476 | 0.086754 | 0.232881 | 0.236981 | 0.541403 |
| Adaptive 0.10 mean | 0.632756 | 0.373849 | 0.060610 | 0.086682 | 0.232959 | 0.237148 | 0.540072 |

Adaptive gating does not meaningfully or consistently outperform `none` or
`both`. Its additional parameters have no empirical justification in these
runs.

## Conclusions

Directional evidence is not predictive evidence. The coupling metric is based
on the coupled-versus-ablated prediction difference and is directly optimized by
an auxiliary future-direction target. It can improve while the coupled feature
remains redundant with recurrence, history, deterministic latent-state, and
patient effects in the main heads.

MH discrimination is the primary failure. Test MH AUC stays near 0.37, below
random ranking, while representative validation MH AUC is near 0.87. That
validation-to-test reversal is more important than any adaptive-weight
difference and suggests split instability, patient heterogeneity, label
construction mismatch, or a sign/ranking failure.

The absolute MH Brier score near 0.087 cannot be judged without the
constant-prevalence Brier score on the same split. Under imbalance, predictions
near prevalence can have a small Brier score while AUC is below 0.5. MH ECE near
0.157 still indicates substantial calibration error.

The patient terms are per-patient intercept lookups with shrinkage. An unseen
test patient receives zero deviation unless warmup/adaptation estimates one.
This is not a hierarchical random-effect distribution and may improve fit for
known patients without improving unseen-patient ranking.

## Recommended fundamental change

1. Separate direction discovery from prediction.
2. Use `none` or a validation-selected fixed direction in the predictor.
3. Estimate direction separately on residualized outcomes with patient effects
   and lagged GI/MH burden.
4. Add coupling to prediction only after matched, repeated patient-split
   ablations improve held-out predictive loss.
5. Replace patient-id lookups with a strict population-only model, a
   hierarchical partial-pooling model, or a separately evaluated personalization
   phase after fixed warmup.
6. Make MH debugging primary: report prevalence and null Brier baselines, verify
   label orientation, bootstrap by patient, inspect patient-level metrics, repeat
   patient splits, and compare recurrence/history/pathway/patient-effect
   ablations.

The current evidence supports coupling as a mechanistic diagnostic, not as a
justified adaptive prediction component.
