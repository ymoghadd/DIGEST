# Proposal: Mathematical and Methodological Interpretation of the Repository

## Executive Summary

The repository contains a general food/compound/family/pathway modeling
library and a benchmark-specific longitudinal recommender. The official GBDT
architecture for the serving-scaled v4 recommendation benchmark is **Selected
2D**, implemented in [`src/gbdt/synthetic/selected2d.py`](src/gbdt/synthetic/selected2d.py).
The larger `JointSymptomRiskModel` described below remains a separate general
application model; it is not the architecture evaluated in the current
Selected 2D confirmatory comparison.

### Official serving-scaled benchmark architecture

Selected 2D is a two-head action-centered Bayesian transition model. At each
decision it predicts GI and mental-health outcomes for every candidate food
from the current observed symptom state, decision-time context, baseline
drivers, decaying nutrient exposures, and a population food-effect block. The
food-dependent terms are centered across the candidate menu, so the model
separates shared transition risk from candidate-specific contrasts. The
population transition is fitted on factual training transitions. A Bayesian
filter updates five food-response directions per outcome from each held-out
patient's factual prefix; it scores a decision before using that decision's
next observed outcome in the filter update.

The exposure memory follows

\[
e_{t+1}=\rho e_t+(1-\rho)\,[y_t-0.5,\ d_{a_t}],
\]

where \(a_t\) is the action that causes the transition to \(t+1\). The
confirmatory grid selected \(\rho\in\{0.45,0.7\}\), ridge strength in
\{10,100\}, and patient-prior variance multiplier in \{1,50\}, using logged
food probability MSE on validation patients only. The selected exposure decay
was 0.7 in all 45 cohorts. This exposure-memory AR(1) is distinct from the
separately tested post-fit AR(1) innovation correction. That correction was
not included in the fresh confirmatory run; its older-cohort diagnostic
improved factual MSE without improving recommendation agreement or regret.

Reproduction entry point:

```bash
./scripts/run_selected2d_confirmatory_v4.sh
```

To recreate the synthetic confirmatory cohorts from a clean checkout, run:

```bash
python scripts/generate_selected2d_confirmatory_v4.py
```

The generator and canonical simulator are outside `comparisons`; the required
food catalog and train-only baseline templates are bundled in
`scripts/data/selected2d_confirmatory_v4/`. The generated cohorts default to
the `comparisons/food_recommendation_augmented/` output location (ignored by
Git) and can be redirected with `--output PATH`.

The script compares Selected 2D with DoFlow on the saved confirmatory cohorts.
Its frozen report is in
[`comparisons/food_recommendation_augmented/results_selected2d_confirmatory_v4`](comparisons/food_recommendation_augmented/results_selected2d_confirmatory_v4/README.md).
That evaluation used 15 fresh simulator seeds and 675 held-out patients. The
agreement difference was +2.62 percentage points with a seed-cluster 95%
interval of [-5.01, +10.55], so the result supports comparability, not a
reliable advantage. The saved cohorts have already been evaluated; rerunning
the command reproduces that examined benchmark, not an independent final test.
The package refit has been checked against the frozen Selected 2D predictions
on those same splits: all 45 cohorts matched exactly without loading oracle
outcomes ([audit script](scripts/audit_selected2d_source_replication_v4.py), [audit report](comparisons/food_recommendation_augmented/results_selected2d_confirmatory_v4/source_replication_check.json)).
It is a synthetic benchmark, not clinical efficacy evidence.

The general application library also implements a population-first temporal
joint GI/MH risk model with mechanistic food features, engineered
patient-history state, distributed lag exposure summaries, optional signed
cross-domain coupling, optional Gaussian-partial-pooled patient intercepts,
and a separate observational treatment model for offline recommendation
analysis.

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

The code is not a deep latent-variable architecture. It is a mostly linear mixed-effects logistic structural model with:

1. optional compound features,
2. optional family features,
3. pathway features enabled by default,
4. same-domain temporal recurrence,
5. deterministic latent patient-state summaries from recent symptom history,
6. distributed lag family/pathway exposure summaries,
7. signed cross-domain coupling through scalar burden states,
8. mediated cross-domain coupling through pathway-support interactions,
9. optional cohort-specific offsets, disabled by default,
10. optional hierarchical patient random intercepts,
11. a separate food-assignment model trained with logistic negative sampling.

The default `ModelComponentConfig` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:48) is important:

- `use_pathway_features=True`
- `use_symptom_history=True`
- `use_context_variables=True`
- `use_temporal_recurrence=True`
- `use_cross_domain_coupling=False`
- `cross_domain_direction="none"`
- `use_cohort_offsets=False`
- `use_compound_features=True`
- `use_family_features=True`
- `use_latent_patient_state=True`
- `use_distributed_lag_features=True`
- `use_patient_effects=False`
- `patient_effect_prior_scale=0.5`
- `constrain_positive_coupling=False`

That broader model remains available for real-data workflows, but it is not
the model behind the current serving-scaled confirmatory recommendation
numbers. Claims about either implementation should cite its own protocol and
evaluation rather than combining their metrics.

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
p(Y^{GI}_{i,t+1}, Y^{MH}_{i,t+1}, B^{GI}_{i,t+1}, B^{MH}_{i,t+1} \mid F_{i,t+1}, S_{it}, X_{it}, H_{it}, i),
\]

where:

- \(F_{i,t+1}\) is the candidate next food,
- \(S_{it} = (Y^{GI}_{it}, Y^{MH}_{it})\) is the previous symptom state,
- \(X_{it}\) is decision-time context,
- \(H_{it}\) is observed history up to time \(t\),
- \(i\) indexes the patient-specific deviation heads when available,
- \(B^{GI}_{i,t+1}\) and \(B^{MH}_{i,t+1}\) are soft burden targets.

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

## Population and Patient Model

The implementation has two distinct personalization mechanisms that should not
be conflated:

1. deterministic history features computed from the patient's observed past;
2. learned patient-id intercept deviations.

For patient \(i\), outcome head \(q\), and transition \(t\rightarrow t+1\), the
general implemented decomposition is

\[
\operatorname{logit}\hat p_{iq,t+1}
=
\underbrace{b_q+\theta_q^\top x_{it}}_{\text{shared population model}}
+
\underbrace{u_{c(i),q}}_{\text{optional cohort offset}}
+
\underbrace{a_{i,q}}_{\text{patient-id deviation}}.
\]

The shared feature vector may be written as

\[
x_{it}
=
\left[
C_{i,t+1},
G_{i,t+1},
P_{i,t+1},
R^{GI}_{it},
R^{MH}_{it},
\phi_{\mathrm{hist}}(H_{it}),
\phi_{\mathrm{state}}(H_{it}),
\phi_{\mathrm{lag}}(H_{it}),
Z_{it},
M_{it},
X^{\mathrm{trans}}_{it}
\right].
\]

The next food \(F_{i,t+1}\), and therefore its compound/family/pathway
representation, is treated as known when predicting the symptoms observed after
that exposure. This is a post-exposure risk model, not a model that forecasts
which food will be consumed.

### Population parameters

The population parameters are initialized and trained only from the training
trajectories passed to `PatientParameters.from_population` and
`train_epoch`. The initialization uses:

\[
b_q^{(0)}
=
\operatorname{logit}
\left(
\frac{1}{N_{\mathrm{train}}}
\sum_{(i,t)\in\mathcal D_{\mathrm{train}}}y_{iqt}
\right),
\]

and covariance-style food coefficients:

\[
\theta_{qg}^{(0)}
=
\frac{1}{N_{\mathrm{train}}}
\sum_{(i,t)\in\mathcal D_{\mathrm{train}}}
(x_{itg}-\bar x_g)(y_{iqt}-\bar y_q).
\]

The per-transition update has the form

\[
\theta_q
\leftarrow
\theta_q
-
\eta
\left[
w_{iqt}(\hat p_{iqt}-y_{iqt})x_{it}
+
\lambda_{\mathrm{prior}}
(\theta_q-\theta_q^{(0)})
\right].
\]

Cross-domain blocks additionally receive an epoch-level proximal L1 update:

\[
\theta_{\mathrm{cross}}
\leftarrow
\operatorname{sign}(\theta_{\mathrm{cross}})
\max
\left(
|\theta_{\mathrm{cross}}|-\eta\lambda_1,
0
\right).
\]

### Deterministic patient-state features

The `latent_state::*` variables are deterministic summaries, not latent random
variables or learned recurrent states. For example, with recent GI burdens
\(g_{i\tau}\),

\[
h^{GI\text{-level}}_{it}
=
\frac{1}{2}g_{it}
+
\frac{1}{2}\operatorname{mean}(g_{i,t-2:t}),
\]

\[
h^{GI\text{-volatility}}_{it}
=
\operatorname{mean}_{\tau=t-6}^{t-1}
|g_{i,\tau+1}-g_{i,\tau}|.
\]

Analogous MH and joint features, a recent flare load, and a seven-observation
GI/MH correlation are included. Their coefficients are shared population
parameters.

### Patient-id deviation heads

For each patient observed during fitting or adaptation, the implementation can
store one scalar intercept deviation per symptom and burden head:

\[
a^{GI}_{i,j},\qquad
a^{MH}_{i,k},\qquad
a^{B,GI}_{i},\qquad
a^{B,MH}_{i}.
\]

Their update is

\[
a_{i,q}
\leftarrow
a_{i,q}
-
\eta
\left[
w_{iqt}(\hat p_{iqt}-y_{iqt})
+
\lambda_{\mathrm{prior}}\tau_a^{-2}a_{i,q}
\right].
\]

The patient effects form an empirical-Bayes logistic random-intercept model:

\[
a_{i,q}\sim\mathcal N(0,\tau_q^2),
\qquad
\tau_q^2\leftarrow\frac{1}{N_q}\sum_i(\hat a_{i,q}^2+V_{i,q}),
\qquad
V_{i,q}\approx(\tau_q^{-2}+0.25n_{i,q})^{-1}.
\]

`patient_effect_prior_scale` supplies the initial scale; separate symptom- and
burden-specific \(\tau_q\) values are inferred during fitting. A new patient
has \(a_{i,q}=0\) unless explicit adaptation estimates its random effect. This
is a Laplace/empirical-Bayes hierarchy, not full posterior sampling.

### Cold-start and adapted evaluation are different estimands

Strict population evaluation uses the frozen training model:

\[
\hat p^{\mathrm{cold}}_{iq,t+1}
=
f_{\hat\theta_{\mathrm{train}}}
(F_{i,t+1},S_{it},X_{it},H_{it}),
\qquad
a_{i,q}=0
\quad\text{for unseen }i.
\]

Sequential adapted evaluation first fits a copy of the model on the labeled
prefix \(H_{it}\):

\[
\hat\theta_{i,t}
=
\operatorname{Adapt}
(\hat\theta_{\mathrm{train}},H_{it}),
\]

then predicts the next transition:

\[
\hat p^{\mathrm{adapt}}_{iq,t+1}
=
f_{\hat\theta_{i,t}}
(F_{i,t+1},S_{it},X_{it},H_{it}).
\]

The current target \(Y_{i,t+1}\) is not included in its own adaptation prefix.
However, adaptation updates a cloned copy of all model parameter blocks, not
only \(a_{i,q}\). Adapted evaluation is therefore an online personalization
estimand and must not be labeled as cold-start population generalization.

## Leakage and Evaluation Integrity Audit

### What is currently clean

For the main predictive AUC/Brier path:

- patients are assigned wholly to train, validation, or test;
- `from_population` receives training trajectories only in the main analysis
  and transfer paths;
- prevalence, class weights, covariance initializers, and patient lookup keys
  are therefore derived from training patients only;
- history passed to a prediction ends at the previous observation;
- target symptoms are used as labels, not input features;
- target-time context values are excluded except for elapsed time;
- validation selects checkpoints and test metrics are computed afterward.

There is no direct use of a test patient's current target label in that same
transition's prediction.

### Practices that can be mistaken for cheating

The transfer and comparison CLIs now default to `adapt_patients=False`.
`--adapt-patients` explicitly opts into using labeled observations through time
\(t\) from the validation or test patient. For transition \(t\rightarrow t+1\), this
uses labeled observations through time \(t\) from the validation or test
patient. This is valid only for a declared online-personalization setting. It is
not a clean estimate of performance on a completely unseen patient with no
labels.

Required reporting policy:

1. primary population metrics: `adapt_patients=False`;
2. secondary online-personalized metrics: `adapt_patients=True`;
3. never compare a cold-start baseline with an adapted proposed model;
4. state the number of warmup observations available before each prediction.

The analysis CLI additionally enforces a two-stage workflow by default:

1. label-blind patient assignment;
2. selection-only output containing train and validation results;
3. no test metrics, test diagnostics, recommendation outcomes, or test plots;
4. explicit one-time test unlocking with `--final-test` after the analysis plan is frozen.

### Outcome-aware split construction

The patient split is disjoint, but `train_test_split_by_patient` stratifies
trajectories using the second observation's MH event indicator and IBS
flare/subtype fields. Outcome-stratified splitting is common and does not expose
test labels to model fitting. It does mean the split algorithm has inspected
outcomes to balance partitions. The manifest must therefore be generated once,
versioned, and frozen before model comparison. Repeatedly choosing split seeds
after looking at test results would be test-set overfitting.

### Validation reuse

Early stopping, learning-rate acceptance, coupling checkpoint selection, and
the optional meta-coupling policy all use validation data. This is permitted,
but the reported validation metrics are selection-biased. Only the untouched
test split can be used for the final predictive claim. Repeated manual
architecture choices based on the same test split also invalidate the test
split, even if the code never trains on it.

### Recommendation candidate leakage

In transfer reporting, `_build_test_recommendation_report` currently receives a
candidate food library built from `train + validation + test`. This does not
affect symptom AUC or Brier, but it exposes the set of test foods to the
recommendation evaluation. Recommendation claims should instead use:

- a candidate catalog fixed externally before splitting; or
- a library constructed from training data only.

Until that is changed, recommendation reports should be treated as qualitative
diagnostics rather than leakage-free policy evaluation.

### Proxy blending

The hard-coded temporal AI4FoodDB proxy blend uses context variables that also
help construct proxy labels. If enabled while evaluating those same proxy
labels, it measures heuristic recovery rather than independent prediction. The
default configuration disables this blend. Proxy-blended results must remain in
the `proxy_task_recovery` bucket and cannot be presented as clinical
generalization.

### Coupling targets

Lagged coupling labels intentionally use future outcomes over a horizon. They
are used only as training labels or evaluation targets, not as predictive
features. That is supervised learning, not leakage. It becomes problematic if
coupling-based checkpoint selection is interpreted as independent evidence for
coupling, because the validation metric is aligned with the auxiliary objective.

## Compliance With the Supplied Mathematical Description

The supplied LaTeX description is a useful conceptual overview, but it is not
an exact description of the current repository.

| Supplied description | Current implementation | Assessment |
| --- | --- | --- |
| Compounds, families, and pathways all enter the default logits | Pathways are on by default; compound and family blocks are off by default | Partial |
| GI and MH symptom heads | Implemented | Close |
| One MH burden head | Separate GI and MH soft burden heads are implemented | Extended |
| Previous symptom vectors provide cross-domain coupling | Direct coupling is compressed to scalar burden, plus mediated burden-by-pathway terms | Material difference |
| Engineered temporal history | Implemented, with additional deterministic state and distributed lags | Extended |
| Cohort offsets | Implemented but disabled in several Flaredown studies | Configuration-dependent |
| Patient-specific model | Implemented as shrinkage-regularized patient-id intercept lookups and optional online adaptation | More specific, not hierarchical |
| Weak positive coupling priors | Initialization is positive, but fitted coupling is signed by default | Partial |
| Squared one-step coupling consistency loss | Available conceptually, but current studies often use lagged-direction logistic supervision | Material difference |
| Adaptive direction selection | Implemented as two learned logistic gates; absent from the supplied equations | Extended |
| Proxy blend at inference | Implemented only when `use_temporal_proxy=True`; disabled by default | Configuration-dependent |
| Food assignment by normalized softmax likelihood | The treatment model uses logistic negative sampling over observed-versus-negative food pairs | Material difference |
| Causal `do` interpretation | The code computes model-based interventions, but observational identification still requires sequential ignorability and adequate adjustment | Strong caveat required |
| IBS as external coupling validation | IBS outcomes are proxy-derived, so this is proxy-task transport rather than biological validation | Weaker than stated |
| Bootstrap, signed-rank, and robustness as routine validation | Helpers exist, but they are not automatically run in every training script | Partial |

The implementation is close to the supplied description at the architectural
level: mechanistic food features, temporal logistic heads, regularized transfer,
coupling, and intervention-style scoring are all present. It is not close enough
for equation-level claims without the implementation-specific qualifications
above.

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

## Six-Week Strategy Benchmark: Native Population-Model Adaptation

The exploratory six-week benchmark is a separate synthetic task with three
initial strategies (usual care, a low-FODMAP program, and *B. longum* NCC3001),
six weekly IBS-SSS and HADS-D proxy measurements, and a 42-day simulated oracle.
It does not contain per-meal foods, compound measurements, family/pathway
exposures, or symptom-item vectors. The repository model therefore receives a
task adapter, while retaining its implemented population architecture.

The current run in
[`comparisons/mh_sensitive_six_week/matched_model_audit_2026_10_06`](comparisons/mh_sensitive_six_week/matched_model_audit_2026_10_06)
uses `JointSymptomRiskModel` and `PatientParameters`, not the separate PyTorch
strategy-response network. Its two scalar proxy outcomes enter as one GI and
one MH soft-label head. Each strategy is encoded as a one-hot categorical
intervention indicator through the model's existing compound-feature input;
these indicators are not chemical compound claims. The model uses its
population logistic symptom/burden heads and same-domain recurrence. Family,
pathway, context, and cross-domain coupling blocks are disabled because the
benchmark has no corresponding measured inputs. Gaussian partial-pooling
patient intercepts are fitted for training patients; for a new validation or
test patient their random effect is zero, giving a cold-start population
prediction.

For each of the fixed seeds 101, 202, and 303, the existing 70/15/15
patient-level split is retained. Only randomized-arm factual weekly outcomes
from training patients enter model fitting. At each epoch, validation selects
the checkpoint by open-loop six-week rollout error, repeatedly applying a
candidate strategy and feeding predicted outcomes forward. All three
candidate predictions are reduced with the benchmark's fixed 0.60 GI / 0.40 MH
utility weights and passed to the same `recommend_scores` selector. The model
and choices are frozen before the held-out test oracle is read. The 42-day
oracle evaluates these choices, but it does not train the model or choose its
checkpoint.

The saved native run obtains 77.78% exact Top-1 and 0.001496 mean regret over
45 held-out patients. It chooses low-FODMAP for all 45, so these figures measure
the population policy produced by this fitted model and equal the constant
low-FODMAP policy on this benchmark. The fit can learn population-level arm
response associations and condition forecasts on baseline/history; this result
does not show that the model learned individual causal treatment effects or
used MH outcomes to personalize strategy selection. The runner,
selected parameters, per-seed metrics, and updated charts are documented in
[`per_model_data_adapters/README.md`](comparisons/mh_sensitive_six_week/matched_model_audit_2026_10_06/per_model_data_adapters/README.md).
The reproducible fit uses up to 500 epochs, learning rate 0.03, and prior
strength 0.02; the checkpoint minimizes validation open-loop six-week rollout
MSE. Coupling auxiliary losses and cross-domain L1 shrinkage are zero for this
adapter. Candidate scores are the six-week mean of the fixed 0.60 GI / 0.40 MH
proxy utility.

A supplementary six-week adaptation of
[`comparisons/joint_nonlinear_calibrated`](comparisons/joint_nonlinear_calibrated)
uses explicit native and natural-spline strategy-by-state coefficients fitted
jointly from zero with L-BFGS-B. It retains both GI and MH outcome heads and
uses the same 0.60 GI / 0.40 MH decision utility. Unlike the native population
fit above, it uses the training split's complete counterfactual outcome oracle
alongside factual reports, so it is privileged oracle-assisted supervision and
must not be treated as a like-for-like result. The best active validation-ranked
fit also recommends low-FODMAP for all 45 held-out patients (77.78% Top-1,
0.001496 mean regret); however, every active fit fails the source method's
validation factual-MSE guardrail, and the guarded policy therefore falls back
to baseline persistence. The implementation uses PyTorch tensor operations as
the numerical backend for the explicit-coefficient optimizer, but does not
construct or train a PyTorch neural-network model. Its active and guarded
results are saved separately under
[`six_week_models/joint_nonlinear`](comparisons/mh_sensitive_six_week/matched_model_audit_2026_10_06/six_week_models/joint_nonlinear).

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

### History summaries, latent patient state, and distributed lags

If `use_symptom_history=True`, the model adds deterministic history features such as:

- overall history length,
- recent GI, MH, and joint means,
- recent trends,
- 1/3/7-step rolling means,
- 1-vs-3 and 3-vs-7 window deltas,
- time-gap summaries,
- family-exposure rolling means and deltas.

If `use_latent_patient_state=True`, it also builds a deterministic patient-state
summary from recent history:

- GI burden level, MH burden level, and joint burden level,
- GI/MH/joint volatility,
- recent GI/MH correlation,
- recent flare load.

If `use_distributed_lag_features=True`, recent food-family and pathway exposures
are summarized over 1, 2, 7, and 14 day windows, with short-vs-week and
week-vs-two-week contrasts for family exposure. Formally, the temporal context is
now a hand-engineered map

\[
H_{it} \mapsto
\bigl[
\phi_{\text{hist}}(H_{it}),
\phi_{\text{state}}(H_{it}),
\phi_{\text{lag}}(H_{it})
\bigr],
\]

implemented by `_history_feature_values`, `_latent_patient_state_values`, and
`_history_family_feature_values` in [src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:483).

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
+ u^{GI}_{j,\text{cohort}}
+ a^{GI}_{ij}.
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
+ u^{MH}_{k,\text{cohort}}
+ a^{MH}_{ik}.
\]

Then

\[
\hat p^{MH}_{k} = \sigma(\eta^{MH}_{k}).
\]

### GI and MH burden heads

The repository also trains separate soft burden heads. The GI burden head uses
GI recurrence and MH-to-GI coupling:

\[
\eta^{B,GI}
=
b^{B,GI}
+ {\alpha^{B,GI}}^\top C
+ {\beta^{B,GI}}^\top G
+ {\gamma^{B,GI}}^\top R^{GI}
+ {\psi^{B,GI}}^\top Z^{MH \to GI}
+ {\omega^{B,GI}}^\top M^{MH \to GI}
+ {\delta^{B,GI}}^\top \phi^{GI}_{ctx}
+ {\eta^{B,GI}}^\top P
+ u^{B,GI}_{\text{cohort}}
+ a^{B,GI}_{i}.
\]

The MH burden head uses MH recurrence and GI-to-MH coupling:

\[
\eta^{B,MH}
=
b^{B,MH}
+ {\alpha^{B,MH}}^\top C
+ {\beta^{B,MH}}^\top G
+ {\lambda^{B,MH}}^\top R^{MH}
+ {\rho^{B,MH}}^\top Z^{GI \to MH}
+ {\omega^{B,MH}}^\top M^{GI \to MH}
+ {\delta^{B,MH}}^\top \phi^{MH}_{ctx}
+ {\eta^{B,MH}}^\top P
+ u^{B,MH}_{\text{cohort}}
+ a^{B,MH}_{i}.
\]

\[
\hat p^{B,GI} = \sigma(\eta^{B,GI}),
\qquad
\hat p^{B,MH} = \sigma(\eta^{B,MH}).
\]

Important implementation detail: burden targets are soft values in \( [0,1] \).
GI burden is the mean GI symptom burden. MH burden is computed from a
short-horizon subset of MH items when available, defaulting to:

- `sleep_disturbance`
- `fatigue`
- `appetite_change`
- `concentration_difficulty`

If those are absent, the code falls back to the mean over all MH items. See
`_symptom_burden`, `_select_short_horizon_mh`, and `_mh_burden` in
[src/gbdt/model.py](/home/ubuntu/GBDT/src/gbdt/model.py:341).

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

### Signed coupling and optional positive floors

After L1 shrinkage, cross-domain coefficients are signed by default. Negative,
positive, and zero coupling are all allowed, so the model can learn protective or
inverse cross-domain associations as well as risk-increasing associations. The
legacy nonnegative clipping policy remains available only when
`constrain_positive_coupling=True`:

\[
\rho \ge 0.05,\qquad
\rho^{B} \ge 0.02,\qquad
\psi \ge 0.0.
\]

The default `ModelComponentConfig` sets `constrain_positive_coupling=False`, so
there is no longer a default directional prior against negative GI-to-MH
coupling.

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

When `--coupling on` is selected for Flaredown fine-tuning, the available
coupling-oriented settings include:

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

With the default `--coupling off`, checkpoint selection uses validation loss.
If coupling is enabled and `select_best_by_coupling=True`, the best checkpoint
is chosen by improved coupling only when main predictive metrics stay within
tolerances for AUC and Brier degradation.

## Practical Interpretation

The repository should therefore be described as implementing:

1. a mechanistically regularized personalized temporal logistic SCM,
2. with pathway-first default features,
3. with deterministic latent patient-state summaries,
4. with distributed lag family/pathway exposure features,
5. with scalar burden-based signed GI/MH coupling,
6. with explicit direct and mediated coupling auxiliaries,
7. with optional cohort-specific calibration heads and Gaussian-partial-pooled
   patient intercepts,
8. with a separately learned observational food-policy model,
9. with model-based intervention and attribution routines,
10. and with offline policy evaluation methods layered on top.

It should not be described as:

- a deep recurrent network,
- a dense symptom-to-symptom cross-domain graph,
- a fully Bayesian hierarchical model,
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
+ \text{engineered history/context}
+ \text{latent patient state}
+ \text{distributed exposure lags}
\Big),
\]

with optional compound/family blocks, cohort offsets, hierarchical patient
intercepts, and coupling. Coupling
is controlled by `--coupling off|on`; direction is controlled separately by
`--cross-domain-direction`. Discovery uses within-patient residual-on-residual
slopes from the coupling-free model. An accepted slope can be imposed as a
non-learnable term with `--fixed-coupling-coefficient`. The utility
`scripts/evaluate_coupling_acceptance.py` requires repeated patient-held-out
validation-loss improvement before coupling is accepted.
