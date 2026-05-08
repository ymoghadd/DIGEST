# Proposal: Mathematical and Methodological Interpretation of the Repository

## Executive Summary

This repository implements a one-step joint GI/MH risk model with mechanistic food features, engineered temporal history, explicit cross-domain coupling, and a separate observational treatment model for offline recommendation analysis.

The implemented feature hierarchy is

\[
\text{food compounds}
\;\rightarrow\;
\text{compound families}
\;\rightarrow\;
\text{pathways}
\;\rightarrow\;
\text{GI/MH risk heads}.
\]

The code is not a generic latent-variable architecture. It is a mostly linear logistic structural model with:

1. optional compound features,
2. optional family features,
3. pathway features enabled by default,
4. same-domain temporal recurrence,
5. cross-domain coupling through scalar burden states,
6. mediated cross-domain coupling through pathway-support interactions,
7. cohort-specific offsets,
8. a separate food-assignment model trained with logistic negative sampling.

The default `ModelComponentConfig` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:48) is important:

- `use_pathway_features=True`
- `use_symptom_history=True`
- `use_context_variables=True`
- `use_temporal_recurrence=True`
- `use_cross_domain_coupling=True`
- `cross_domain_direction="both"`
- `use_cohort_offsets=True`
- `use_compound_features=False`
- `use_family_features=False`

So the default scientific claim should be phrased as: the repository mainly trains pathway-aware logistic heads with engineered temporal history and explicit GI/MH coupling, while compound and family terms exist as configurable ablations rather than the default active representation.

## Current Execution Methodology

The repository’s default reporting path is:

1. pretrain on temporal AI4FoodDB,
2. fine-tune and select checkpoints on Flaredown,
3. evaluate externally on IBS multi-omics,
4. run coupling and cohort-offset ablations,
5. optionally add bootstrap and permutation uncertainty analysis.

Primary scripts:

```bash
./scripts/run_primary_flaredown_secondary_ibs_pipeline.sh
./scripts/run_coupling_v2_pipeline.sh
./scripts/run_flaredown_coupled_vs_no_coupling.sh
bash scripts/run_flaredown_cohort_offsets_vs_no_offsets.sh
./scripts/run_pretrain_flaredown_and_ibs_multi_seed.sh
python scripts/eval_flaredown_coupling_uncertainty.py --suite-dir <suite>
```

The implementation in [src/gbdt/transfer.py](/home/ubuntu/GBDT/src/gbdt/transfer.py:364) also makes the reporting policy explicit:

- Flaredown transfer is treated as `observed_label_evaluation`.
- IBS transfer is treated as `proxy_task_recovery` unless replaced by direct clinical outcomes.
- interpretability outputs are reported separately from predictive validation.

## Implemented Problem Formulation

For a transition from time \(t\) to \(t+1\), the model predicts

\[
p(Y^{GI}_{i,t+1}, Y^{MH}_{i,t+1}, B^{MH}_{i,t+1} \mid F_{i,t+1}, S_{it}, X_{it}, H_{it}),
\]

where:

- \(F_{i,t+1}\) is the candidate next food,
- \(S_{it} = (Y^{GI}_{it}, Y^{MH}_{it})\) is the previous symptom state,
- \(X_{it}\) is decision-time context,
- \(H_{it}\) is observed history up to time \(t\),
- \(B^{MH}_{i,t+1}\) is a short-horizon MH burden target.

In the code, decision-time context is deliberately restricted to information available before the next observation. The transition context in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:714) is

\[
X_{it}^{\text{trans}} =
\bigl[
X_{it}^{\text{prev}},
\operatorname{prev\_ctx}(X_{it}^{\text{prev}}),
\text{time\_gap}_{t \to t+1}
\bigr],
\]

with

\[
\text{time\_gap}_{t \to t+1} = \max(\tau_{i,t+1} - \tau_{it}, 0).
\]

This prevents leakage of target-time context into training or evaluation.

## Data Roles Actually Reflected in the Code

The repository code currently supports and names the following cohort heads:

\[
\{\text{nhanes},\ \text{ai4fooddb},\ \text{ai4fooddb\_temporal},\ \text{ibs\_multi\_omics},\ \text{flaredown}\}.
\]

That set is hard-coded as `COHORT_HEADS` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:25).

Methodologically, the implemented workflow emphasizes:

- temporal AI4FoodDB for proxy-rich pretraining,
- Flaredown for observed-label fine-tuning and checkpoint selection,
- IBS multi-omics for external transfer and proxy-task recovery,
- cohort offsets to absorb systematic dataset-specific calibration shifts.

Resources such as FooDB and FoodAtlas are used through the mechanistic graph construction layer, not as supervised outcome cohorts.

## Mechanistic Representation Layer

### Compound to family map

For a food with compound vector \(c\), family exposure is

\[
G_g = \sum_m c_m w_{m \to g}.
\]

This is implemented in:

- [src/gbdt/knowledge_graph.py](/home/ubuntu/GBDT/src/gbdt/knowledge_graph.py:145) for prior graph exposures,
- [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:1097) for learnable patient parameters.

The prior \(w_{m \to g}\) comes from:

1. direct `compound_to_family` weights,
2. fallback nutrient-family mappings in `NUTRIENT_FAMILY_MAP`,
3. optional FoodAtlas enrichment that merges chemical alias matches into family assignments.

The learned implementation uses a bounded update:

\[
w^{\text{new}}_{m \to g}

=
\Pi_{[L_{mg}, U_{mg}]}
\left(
w_{m \to g} - \eta \, \partial_{w_{m \to g}} \mathcal{L}
\right),
\]

where the projection interval is centered on the prior weight with limited deviation, as implemented by `_bounded_prior_update` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:294).

### Family to pathway map

Pathway activations are

\[
P_p = \sum_g G_g u_{g \to p}.
\]

This is implemented in [src/gbdt/knowledge_graph.py](/home/ubuntu/GBDT/src/gbdt/knowledge_graph.py:168).

The default pathway prior is deterministic and fixed by `DEFAULT_FAMILY_TO_PATHWAY`, for example:

- `fodmap -> osmotic_load, fermentation_pressure, gut_brain_signal`
- `omega3 -> anti_inflammatory, hpa_axis_regulation, gut_brain_signal`
- `polyphenol -> anti_inflammatory, gut_brain_signal`

### Pathway to domain support

Domain support is

\[
S_d = \sum_p P_p v_{p \to d},
\qquad d \in \{\text{gi}, \text{mh}\}.
\]

This is implemented in [src/gbdt/knowledge_graph.py](/home/ubuntu/GBDT/src/gbdt/knowledge_graph.py:176).

The sign of \(v_{p \to d}\) matters. For example, the defaults encode protective effects for anti-inflammatory or serotonin-related pathways:

- \(v_{\text{anti\_inflammatory} \to gi} = -0.4\)
- \(v_{\text{anti\_inflammatory} \to mh} = -0.4\)
- \(v_{\text{serotonin\_synthesis} \to mh} = -0.6\)

So pathway activations can lower risk, not only increase it.

## Temporal State and Engineered Features

The model is one-step rather than recurrent-neural, but it does carry history through deterministic summaries.

### Same-domain recurrence

GI heads use previous GI symptom values:

\[
R^{GI}_{it} = Y^{GI}_{it}.
\]

MH heads use previous MH symptom values:

\[
R^{MH}_{it} = Y^{MH}_{it}.
\]

These are disabled only if `use_temporal_recurrence=False`.

### Cross-domain coupling states

The direct cross-domain state is not the full opposite-domain symptom vector. The implementation compresses it to a scalar burden:

\[
Z^{GI \to MH}_{it} = \operatorname{mean}(Y^{GI}_{it}),
\qquad
Z^{MH \to GI}_{it} = \operatorname{mean}(Y^{MH}_{it}).
\]

This is implemented by `_gi_coupling_state` and `_mh_coupling_state` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:610).

So the active cross-domain coefficients are:

- \( \rho_k \) on `gi_burden` for MH heads,
- \( \psi_j \) on `mh_burden` for GI heads,

not dense symptom-to-symptom cross-domain matrices.

### Mediated cross-domain coupling

The model also includes a pathway-mediated coupling feature:

\[
M^{GI \to MH}_{it,d}
=
\operatorname{burden}(Y^{GI}_{it}) \cdot S_d,
\]

\[
M^{MH \to GI}_{it,d}
=
\operatorname{burden}(Y^{MH}_{it}) \cdot S_d.
\]

In code, the active keys are:

- `gi_burden_x_pathway_support_mh` for MH heads,
- `mh_burden_x_pathway_support_gi` for GI heads,

with auxiliary blocks `omega_mh`, `omega_gi`, and `omega_mh_burden`.

### History summaries

If `use_symptom_history=True`, the model also adds deterministic history features such as:

- overall history length,
- recent GI, MH, and joint means,
- recent trends,
- 1/3/7-step rolling means,
- 1-vs-3 and 3-vs-7 window deltas,
- time-gap summaries,
- family-exposure rolling means and deltas.

Formally, this is a hand-engineered map

\[
H_{it} \mapsto \phi_{\text{hist}}(H_{it}),
\]

implemented by `_history_feature_values` and `_history_family_feature_values` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:446).

## Structural Risk Heads

### GI symptom head

For GI symptom \(j\), the implemented linear predictor is

\[
\eta^{GI}_{j}
=
b^{GI}_{j}
+ \mathbf{1}_{\text{cmp}} \, {\alpha^{GI}_{j}}^\top C
+ \mathbf{1}_{\text{fam}} \, {\beta^{GI}_{j}}^\top G
+ {\gamma_j}^\top R^{GI}
+ {\psi_j}^\top Z^{MH \to GI}
+ {\omega^{GI}_j}^\top M^{MH \to GI}
+ {\delta^{GI}_j}^\top \phi^{GI}_{ctx}
+ {\eta^{GI}_j}^\top P
+ u^{GI}_{j,\text{cohort}}.
\]

Then

\[
\hat p^{GI}_{j} = \sigma(\eta^{GI}_{j}),
\qquad
\sigma(z)=\frac{1}{1+e^{-z}}.
\]

### MH symptom head

For MH symptom \(k\),

\[
\eta^{MH}_{k}
=
b^{MH}_{k}
+ \mathbf{1}_{\text{cmp}} \, {\alpha^{MH}_{k}}^\top C
+ \mathbf{1}_{\text{fam}} \, {\beta^{MH}_{k}}^\top G
+ {\lambda_k}^\top R^{MH}
+ {\rho_k}^\top Z^{GI \to MH}
+ {\omega^{MH}_k}^\top M^{GI \to MH}
+ {\delta^{MH}_k}^\top \phi^{MH}_{ctx}
+ {\eta^{MH}_k}^\top P
+ u^{MH}_{k,\text{cohort}}.
\]

Then

\[
\hat p^{MH}_{k} = \sigma(\eta^{MH}_{k}).
\]

### MH burden head

The repository also trains a separate burden head:

\[
\eta^{B}
=
b^{B}
+ {\alpha^{B}}^\top C
+ {\beta^{B}}^\top G
+ {\lambda^{B}}^\top R^{MH}
+ {\rho^{B}}^\top Z^{GI \to MH}
+ {\omega^{B}}^\top M^{GI \to MH}
+ {\delta^{B}}^\top \phi^{MH}_{ctx}
+ {\eta^{B}}^\top P
+ u^{B}_{\text{cohort}}.
\]

\[
\hat p^{B} = \sigma(\eta^{B}).
\]

Important implementation detail: the burden target is not a binary diagnosis. It is a soft target in \([0,1]\) computed as the mean of a short-horizon subset of MH items, defaulting to:

- `sleep_disturbance`
- `fatigue`
- `appetite_change`
- `concentration_difficulty`

If those are absent, the code falls back to the mean over all MH items. See `_select_short_horizon_mh` and `_mh_burden` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:341).

## Temporal Proxy for AI4FoodDB Temporal

When `use_temporal_proxy=True` and the cohort indicator is temporal AI4FoodDB, the structural predictions are blended with a hand-built proxy model in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:2250).

That proxy computes GI and stress-like outcomes from activity, water, fiber, sugar, fat, alcohol, caffeine, sleep, stress, and glucose variability. The final risk is a convex combination:

\[
\hat p_{\text{final}} = 0.25 \, \hat p_{\text{structural}} + 0.75 \, \hat p_{\text{proxy}}.
\]

This is a hard-coded implementation choice and should be described as proxy blending, not as learned latent fusion.

## Initialization Strategy

Population initialization is implemented in `PatientParameters.from_population` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:1191).

### Intercepts

For each head, the intercept is initialized from empirical prevalence:

\[
b = \operatorname{logit}(\bar y),
\qquad
\operatorname{logit}(p)=\log\frac{p}{1-p}.
\]

### Food-effect coefficients

Compound and family coefficients are initialized from centered exposure-outcome products:

\[
\alpha_{jm}^{(0)}
=
\frac{1}{n}\sum_{r=1}^n
\bigl(c_{rm}-\bar c_m\bigr)
\bigl(y_{rj}-\bar y_j\bigr),
\]

\[
\beta_{jg}^{(0)}
=
\frac{1}{n}\sum_{r=1}^n
\bigl(G_{rg}-\bar G_g\bigr)
\bigl(y_{rj}-\bar y_j\bigr).
\]

This is covariance-style initialization, not a full regression solve.

### Recurrence and coupling priors

The code seeds:

- same-symptom temporal recurrence near \(0.4\),
- off-diagonal same-domain recurrence near \(0.05\),
- GI-to-MH burden coupling near \(0.15\),
- MH-to-GI burden coupling near \(0.1\),
- MH burden head GI coupling near \(0.05\).

### Pathway priors

Pathway coefficients are initialized from pathway-to-domain support:

\[
\eta_{jp}^{(0)} = 0.2 \, v_{p \to d}.
\]

So pathway signs inherit the mechanistic prior directly.

## Training Objective

Training is implemented by `PatientParameters.train_epoch` and `JointSymptomRiskModel.training_loss` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:1486) and [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:2464).

### Main supervised loss

For any label \(y \in [0,1]\) and prediction \(\hat p\),

\[
\ell_{\log}(y,\hat p)
=
-y \log \hat p - (1-y)\log(1-\hat p).
\]

The total per-transition supervised part is approximately

\[
\mathcal{L}_{\text{sup}}
=
\sum_j w^{GI}_j \, \ell_{\log}(Y^{GI}_j,\hat p^{GI}_j)
+
\sum_k w^{MH}_k \, \ell_{\log}(Y^{MH}_k,\hat p^{MH}_k)
+
w^B \, \ell_{\log}(B^{MH},\hat p^B).
\]

The effective weights include:

1. class-imbalance weights,
2. lower trust for inferred labels,
3. global MH and burden multipliers.

Implemented constants:

- `MH_LOSS_WEIGHT = 1.0`
- `MH_BURDEN_LOSS_WEIGHT = 1.5`
- `INFERRED_GI_LABEL_WEIGHT = 0.5`
- `INFERRED_MH_LABEL_WEIGHT = 0.6`

### Class weighting

Positive-class weights are computed as

\[
w^+_s = \min\!\left(5,\max\!\left(1,\frac{n^-_s}{n^+_s}\right)\right).
\]

Only positive labels receive that extra factor; negative labels keep weight \(1\).

### Prior shrinkage

Each parameter update includes quadratic shrinkage toward its initialized prior:

\[
\lambda_{\text{prior}} (\theta - \theta^{\text{prior}}).
\]

This is applied directly inside SGD-style updates rather than through a separately accumulated penalty tensor.

### Cross-domain sparsity

After each epoch, cross-domain parameter blocks are soft-thresholded:

\[
\theta \leftarrow \operatorname{sign}(\theta)\max(|\theta|-\lambda,0).
\]

This is implemented by `l1_shrink_cross_domain`.

### Coupling floors

The model then clips some cross-domain parameters to nonnegative floors:

\[
\rho \ge 0.05,\qquad
\rho^{B} \ge 0.02,\qquad
\psi \ge 0.0.
\]

So the default implementation encodes a directional prior against negative GI-to-MH coupling.

## Explicit Coupling Auxiliary Losses

This is the most distinctive implemented math.

### Direct burden-level GI to MH coupling

Let

\[
\hat p^B_{\text{full}}
\]

be the MH burden prediction with GI coupling active, and let

\[
\hat p^B_{\text{abl}}
\]

be the same prediction with GI coupling removed from the previous state. The predicted direct cross-domain contribution is

\[
\Delta^{B}_{\text{pred}}
=
\hat p^B_{\text{full}} - \hat p^B_{\text{abl}}.
\]

For the default `one_step_delta` target mode, the burden coupling target is

\[
\Delta^{B}_{\text{obs}}
=
B^{MH}_{t+1} - B^{MH}_{t}.
\]

The auxiliary penalty is

\[
\mathcal{L}_{\text{direct-coup}}
=
\lambda_{\text{direct}} \, \omega_t \,
\bigl(\Delta^{B}_{\text{pred}} - \Delta^{B}_{\text{obs}}\bigr)^2.
\]

### Conditional symptom-level GI to MH coupling

For each MH symptom \(k\),

\[
\Delta^{MH}_{k,\text{pred}}
=
\hat p^{MH}_{k,\text{full}} - \hat p^{MH}_{k,\text{abl}},
\]

\[
\Delta^{MH}_{k,\text{obs}}
=
Y^{MH}_{k,t+1} - Y^{MH}_{k,t}.
\]

The corresponding penalty is

\[
\mathcal{L}_{\text{cond-coup}}
=
\lambda_{\text{cond}} \, \omega_t
\sum_k \bigl(\Delta^{MH}_{k,\text{pred}} - \Delta^{MH}_{k,\text{obs}}\bigr)^2.
\]

### Lagged-direction variant

If `coupling_target_mode="lagged_direction"`, the target changes from one-step delta regression to a directional classification problem over a future window of length `coupling_horizon`. The code builds:

\[
\Delta^{\text{future}}_{MH}
=
\operatorname{mean}_{h=1}^{H} B^{MH}_{t+h} - B^{MH}_{t,\text{baseline}},
\]

with a deadzone-based indicator

\[
d_t = \mathbf{1}\{\Delta^{\text{future}}_{MH} > 0\},
\]

and weight

\[
w_t^{\text{dir}} = \mathbf{1}\{|\Delta^{\text{future}}_{MH}| \ge \text{deadzone}\}.
\]

The predicted coupling contribution is scaled into a probability by

\[
\pi_t = \sigma(\kappa \, \Delta_{\text{pred}}),
\]

where \(\kappa =\) `coupling_direction_scale`.

## Transition Weighting for Coupling

Coupling losses are downweighted on uninformative transitions. The code sets

\[
\omega_t=
\begin{cases}
1, & |\Delta^{GI}_t| \ge 0.1 \\
1, & \max(B^{GI}_{t}, B^{GI}_{t+1}) \ge 0.1 \\
0.25, & \text{otherwise.}
\end{cases}
\]

This is implemented by `_coupling_transition_weight` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:402).

## Treatment Assignment Model

The proposal should reflect the actual implementation rather than a full multinomial policy fit.

### Pairwise utility

For candidate food \(f\),

\[
U(f; S_t, X_t, H_t) = \theta^\top \phi(f, S_t, X_t, H_t),
\]

where \(\phi\) includes:

- family exposures,
- pathway activations,
- previous GI burden,
- previous MH burden,
- previous joint burden,
- family-burden interactions,
- pathway-joint-burden interactions,
- context features,
- family-context interactions,
- similarity to the previous food in family space.

See `TreatmentAssignmentModel._pair_features` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:104).

### How it is trained

The model is fit on positive observed actions and sampled negatives with logistic loss:

\[
\ell_{\text{treat}} =
-a \log \sigma(U) - (1-a)\log(1-\sigma(U)),
\qquad a \in \{0,1\}.
\]

This is not directly trained as a softmax over the full action space.

### How it is used at inference time

At inference, candidate logits are converted into a softmax distribution:

\[
\pi_b(f \mid S_t,X_t,H_t)
=
\frac{\exp(U(f)-c)}{\sum_{f'} \exp(U(f')-c)},
\]

with \(c = \max_{f'} U(f')\) for numerical stability.

So the implementation is: logistic negative-sampling fit, softmax deployment.

## Counterfactual and Causal Semantics

### One-step intervention estimate

`estimate_do_risk` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:2379) computes the model-based response under an explicit food intervention:

\[
\widehat{P}(S_{t+1} \mid do(F_{t+1}=f), S_t, X_t, H_t).
\]

This is a one-step g-formula style estimate inside the fitted structural model, not an externally identified causal effect from raw data alone.

### Family contribution attribution

For family \(g\), the repository reports leave-one-family-out counterfactual contrasts:

\[
\Delta_g^{GI}
=
\operatorname{AggGI}\bigl(\hat S^{\text{full}}\bigr)
-
\operatorname{AggGI}\bigl(\hat S^{-g}\bigr),
\]

\[
\Delta_g^{MH}
=
\operatorname{AggMH}\bigl(\hat S^{\text{full}}\bigr)
-
\operatorname{AggMH}\bigl(\hat S^{-g}\bigr).
\]

This is implemented in `estimate_family_contributions`.

### Abduction-action-prediction support

The repository also supports an abduction step in `abduce_exogenous_noise`, followed by intervention with fixed exogenous noise. That gives a standard SCM-style twin-network workflow:

1. abduce noise from the observed transition,
2. intervene on food,
3. predict the counterfactual next state under the same latent noise draw.

This is a model-based SCM capability, not a proof of identification from the observational cohort.

## Evaluation Metrics

Evaluation is implemented in [src/gbdt/evaluation.py](/home/ubuntu/GBDT/src/gbdt/evaluation.py:1325).

### Discrimination and calibration

The repository computes:

- pooled GI AUC,
- pooled MH AUC,
- pooled GI average precision,
- pooled MH average precision,
- patient-averaged GI and MH Brier scores,
- patient-averaged GI and MH expected calibration error.

The ECE is the standard binned version:

\[
\operatorname{ECE}
=
\sum_{b=1}^B \frac{n_b}{n}
\left|
\operatorname{conf}(b)-\operatorname{acc}(b)
\right|.
\]

### MH short-horizon burden and delta recovery

The model also reports:

\[
\operatorname{MAE}\bigl(\hat B^{MH}_{t+1}, B^{MH}_{t+1}\bigr),
\qquad
\operatorname{RMSE}\bigl(\hat B^{MH}_{t+1}, B^{MH}_{t+1}\bigr),
\]

and

\[
\operatorname{MAE}\bigl(\hat B^{MH}_{t+1}-B^{MH}_{t},\ B^{MH}_{t+1}-B^{MH}_{t}\bigr),
\]

with the corresponding RMSE.

### Coupling metrics actually used

The summary field `coupling_*` is not the generic dependence metric. It is the explicit ablation-based GI-to-MH coupling metric.

For each usable transition,

\[
\Delta^{\text{exp}}_t
=
\hat B^{MH}_{t+1,\text{full}}
-
\hat B^{MH}_{t+1,\text{ablated coupling}},
\]

\[
\Delta^{\text{obs}}_t
=
B^{MH}_{t+1} - B^{MH}_{t}.
\]

Then the repository reports:

\[
\text{coupling\_slope}
=
\frac{\sum_t (\Delta^{\text{exp}}_t-\bar\Delta^{\text{exp}})
(\Delta^{\text{obs}}_t-\bar\Delta^{\text{obs}})}
\sum_t (\Delta^{\text{exp}}_t-\bar\Delta^{\text{exp}})^2},
\]

and Spearman rank correlation between the same quantities.

It also breaks this into:

- combined explicit GI-to-MH coupling,
- direct-only GI-to-MH coupling,
- mediated-only GI-to-MH coupling,
- reverse MH-to-GI coupling.

Separate `cross_domain_dependence_*` metrics use history ablation rather than parameter-block ablation and should be interpreted differently.

## Offline Recommendation Evaluation

The repository includes two offline recommendation analyses.

### Off-policy cost evaluation

In `evaluate_recommendation_policy_offline`, the target policy is a softmax over negative recommendation objectives:

\[
\pi_{\text{target}}(f)
=
\frac{\exp(-Q(f)/T)}{\sum_{f'} \exp(-Q(f')/T)}.
\]

The behavior policy is the learned treatment model with uniform smoothing:

\[
\tilde \pi_b(f)
=
(1-\alpha)\pi_b(f) + \alpha \frac{1}{|\mathcal{A}|}.
\]

Importance weights are

\[
w_t = \frac{\pi_{\text{target}}(a_t)}{\tilde \pi_b(a_t)}.
\]

The code reports:

- direct method,
- IPS,
- self-normalized IPS,
- doubly robust,
- effective sample size

with

\[
\operatorname{ESS} = \frac{\left(\sum_t w_t\right)^2}{\sum_t w_t^2}.
\]

### Observed follow-vs-ignore outcome analysis

In `evaluate_recommendation_outcomes`, the repository:

1. scores whether the observed action followed the recommendation,
2. fits a logistic propensity model for follow-vs-ignore,
3. compares followed and ignored burdens,
4. computes IPW-adjusted contrasts,
5. runs Rosenbaum-style sensitivity analysis on nearest-propensity matched pairs.

This is observational robustness analysis, not randomized validation.

## Transfer Training and Checkpoint Selection

Transfer fine-tuning in [src/gbdt/transfer.py](/home/ubuntu/GBDT/src/gbdt/transfer.py:364) uses:

- train/validation/test splits by patient,
- adaptive learning-rate backoff within epoch,
- early stopping,
- optional coupling-based checkpoint selection under guardrails.

For Flaredown fine-tuning, defaults are intentionally coupling-oriented:

- `coupling_weight_scale=2.0`
- `coupling_warmup_epochs=8`
- `select_best_by_coupling=True`

The coupling weight schedule is linear warmup:

\[
\lambda_{\text{coup}}(e)
=
1 + (\lambda_{\text{final}}-1)\,
\frac{e-1}{E_{\text{warm}}-1},
\]

clipped to \([1,\lambda_{\text{final}}]\).

If `select_best_by_coupling=True`, the best checkpoint is chosen by improved coupling only when main predictive metrics stay within tolerances for AUC and Brier degradation.

## Practical Interpretation

The repository should therefore be described as implementing:

1. a mechanistically regularized one-step logistic SCM,
2. with pathway-first default features,
3. with scalar burden-based GI/MH coupling,
4. with explicit direct and mediated coupling auxiliaries,
5. with cohort-specific calibration heads,
6. with a separately learned observational food-policy model,
7. with model-based intervention and attribution routines,
8. and with offline policy evaluation methods layered on top.

It should not be described as:

- a deep recurrent network,
- a dense symptom-to-symptom cross-domain graph,
- a fully identified causal effect estimator from raw cohorts alone,
- or a multinomial treatment policy trained directly by maximum likelihood over all foods.

## Bottom-Line Mathematical Summary

The repository’s default predictive core is:

\[
\hat S_{t+1}
=
\sigma\!\Big(
\text{intercept}
+ \text{pathway effects}
+ \text{same-domain recurrence}
+ \text{cross-domain burden coupling}
+ \text{mediated pathway-support coupling}
+ \text{engineered history/context}
+ \text{cohort offset}
\Big),
\]

with optional compound and family blocks, prior-centered SGD updates, L1 shrinkage on cross-domain terms, explicit coupling auxiliary losses, and one-step intervention semantics inside the fitted structural model.
