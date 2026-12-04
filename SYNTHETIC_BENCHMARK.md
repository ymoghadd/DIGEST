## Recommendation ground truth v2 (2026-09-29)

New runs use `expected_joint_burden_v2`: the food minimizing conditional expected
50% GI + 50% MH burden. The oracle integrates future Gaussian logit noise using
64-point Gauss-Hermite quadrature; it does not substitute zero noise. The observed
state, patient parameters, candidate foods and factual simulator remain unchanged.
All callers of `oracle_recommendation_label`, including training ranking and
calibration targets, use this definition by default. Oracle information remains
restricted to existing train-only supervision and post-selection evaluation paths.

Evaluation records `oracle_label_version`; primary accuracy, regret and ranks use
expected outcomes. `realized_top1_accuracy`, `realized_mean_regret` and row-level
`realized_*` fields retain the old hindsight diagnostic. Explicit
`noise_mode="realized"` reproduces historical oracle scores. Existing artifacts
without a label version use the old realized-noise definition and must not be
pooled with v2 metrics. Regenerate saved datasets to export v2 oracle labels and
retrain any oracle-supervised ranking/calibration heads before reporting a v2 run.

A separate validation-only audit in
`artifacts/expected-ground-truth-v2/frozen_prediction_audit.json` verifies the old
scores against regenerated data, then rescores unchanged predictions from
`ranking-hard-top1`. Accuracy is 76.02%, 81.02%, and 75.00% (77.35% pooled).
879/2,940 labels change. New food counts for IDs 0–5 are
730, 677, 0, 834, 166, 533. No class balancing is imposed: food 2 is never the
expected winner in these validation states. Historical artifacts and the reserved
test set are untouched. This is a target-definition change, not a model gain;
the historical ~70.8% noisy-winner ceiling does not apply to this target.

# Synthetic gut–brain mechanism benchmark

This additive MVP coexists with Flaredown, IBS and AI4FoodDB. It changes no existing
source files or model architecture. It tests explicit mechanism attribution, not
biological realism or identification of causal effects from observational data.

## Files and integration

| New file | Purpose |
| --- | --- |
| `src/digest/synthetic/__init__.py` | Public generation API |
| `src/digest/synthetic/config.py` | Frozen simulator configuration, global coupling scenarios |
| `src/digest/synthetic/foods.py` | Six-food, two-compound/family/pathway vocabulary |
| `src/digest/synthetic/oracle.py` | Independent structural equations and fixed-noise counterfactuals |
| `src/digest/synthetic/simulator.py` | Native trajectories, observational assignment, serialization, separation assertions |
| `src/digest/synthetic/evaluation.py` | Existing trainer/ablation integration, diagnostics, oracle response comparisons |
| `scripts/generate_synthetic_gut_brain_dataset.py` | Dataset generation command |
| `scripts/run_synthetic_coupling_benchmark.py` | Scenario benchmark command |
| `tests/test_synthetic.py` | Focused scientific and compatibility checks |
| `SYNTHETIC_BENCHMARK.md` | Inspection findings, usage and interpretation |

No existing files need modification. `fit_observed` calls the existing
`PatientParameters.from_population`, `_prepare_population_transitions`, and
`PatientParameters.train_epoch`. It accepts only observed trajectories. The fit
uses a fixed final epoch, with no validation selection or test-driven tuning.
Validation and held-out test results are both reported; patient adaptation is off.

## Inspected repository representation

`schemas.py` defines frozen, slotted `PatientTrajectory(patient_id, observations)`,
`PatientObservation(time_index, food, symptoms, context)`, `FoodItem` with a compound
dictionary, `SymptomState` with GI/MH dictionaries, and `ContextFeatures.values`.
The nested dictionaries remain mutable; slots alone do not prevent leakage.

The MVP uses one scalar severity per domain: `abdominal_pain` and `fatigue`, each
in [0,1]. This makes symptom means and burden targets identical. These are soft
severities, not Bernoulli draws; prevalence summaries explicitly state their
thresholds. Repository GI burden is the arithmetic symptom mean. MH burden
selects available `sleep_disturbance`, `fatigue`, `appetite_change`, and
`concentration_difficulty`, falling back to all MH symptoms.

For transition index i, the repository consumes **observation[i].food** with
**observation[i-1].symptoms/context**, and history `observations[:i]`, to predict
observation[i].symptoms. Accordingly, food[i] records the action selected from
state[i-1]; it is an incoming action, not an action selected after outcome[i].
Observation 0 is an initial state/incoming-food boundary condition. There are
L-1 assigned, supervised actions per L-observation trajectory. Context is uniform
on [-1,1] and known before action assignment. No target context enters prediction.
`time_index` is an integer day; `_transition_context` derives `time_gap_days`.

`_history_feature_values` and `_history_family_feature_values` summarize 1/3/7
observations. Distributed family/pathway windows are **1/2/7/14 days**, inclusive,
relative to the last history observation, not 1/3/7/14 steps. Latent state uses
recent 1/3-observation levels and up to seven observations for volatility,
correlation, and flare summaries. With daily observations, i>=15 supplies a full
14-day span: default L=50 gives 35/49=71.4% fully warmed transitions. Minimum L=30
gives 15/29; increase L for higher coverage. Actual existing feature builders are
checked on every fully warmed transition. The SCM itself is first-order Markov;
long histories populate the fitted model's existing features without introducing
a separate long-lag DGP.

`train_test_split_by_patient` uses seeded, cohort-grouped 70/10/20 allocation and
optional outcome stratification. The benchmark disables outcome stratification,
generates unique IDs, and stores the split manifest. All transitions for one
patient stay together. Cold-start here means unseen patients without parameter
adaptation; their observed past remains available for sequential prediction.

## Food mapping and independent SCM

Synthetic food compounds c1/c2 map deterministically to families g1/g2, then
pathways p1/p2. p1 supplies GI support and p2 supplies MH support. No real ontology
or inferred food mapping is loaded. Six compound-dose pairs are (0,0), (1,0),
(0,1), (1,1), (0.3,0.7), (0.7,0.3). Including both zero and joint exposure avoids
the identity p1+p2=constant, which would alias direct and mediated features.

The existing compound, family and pathway feature blocks all receive these
exposures. Compound-to-family learning is frozen with the existing
`compound_weight_lr_scale=0`; family/pathway risk heads remain trainable. Raw
compound/family/pathway blocks are correlated, so attribution among food main
effects is not an objective. Fixed graph weights are observed mechanistic input;
true outcome-effect coefficients are oracle-only.

For previous burdens g,m, context x, patient nuisance parameters theta, and fixed
realized Gaussian logit noises eG,eM:

```text
GI_next = sigmoid(bG + aG*g + s*(1.0*p1 - 0.5*p2) + c*x
                  + psi_direct*m + psi_mediated*m*p1 + eG)
MH_next = sigmoid(bM + aM*m + s*(-0.4*p1 + 0.9*p2) + c*x
                  + rho_direct*g + rho_mediated*g*p2 + eM)
```

The default patient distributions are independent uniforms: baselines [-1.8,-1.2],
each persistence [0.6,1.2], food susceptibility [0.7,1.3], noise standard deviation
[0.25,0.5], context sensitivity [0.2,0.5], and each food preference [-0.5,0.5].
Parameters persist within patients. All four coupling coefficients are global.
The simulator never imports fitted coefficients or calls model prediction.

Action logits are `preference[action] + 0.6*repeat - 1.2*g*c1 - 0.9*m*c2
+ 0.4*x*(c1-c2)`. Probabilities mix their softmax with 20% uniform exploration,
giving every action at least 0.2/6 probability. All probabilities and the chosen
action's exact probability are retained in oracle metadata. Assignment is
observational and nuisance preferences are hidden; no propensity correction is
performed in this MVP.

| Scenario | rho direct | rho mediated | psi direct | psi mediated |
| --- | ---: | ---: | ---: | ---: |
| null (A) | 0 | 0 | 0 | 0 |
| direct (B) | 1 | 0 | 0 | 0 |
| mediated (C) | 0 | 1.5 | 0 | 0 |
| combined (D) | 1 | 1.5 | 0 | 0 |
| reverse | 0 | 0 | 1 | 1.5 |
| bidirectional (E) | 1 | 1.5 | 1 | 1.5 |

The Python API accepts arbitrary `Coupling` values, including reverse direct-only
or mediated-only cases. Use `dataclasses.replace` on `SimulatorConfig` to change
nuisance distributions or food-effect coefficients. Patient-specific coupling,
missingness, cohort shift, policy estimators and recommendation regret are absent.

## Exact coupling metrics and their limits

The wrapper calls `evaluation._explicit_coupling_pair_metrics` without alteration.
Tests verify equality with `evaluate_model`'s corresponding summary fields.

| Output | Repository summary field | Removed parameters |
| --- | --- | --- |
| combined | coupling_slope / combined_explicit_gi_to_mh_coupling_slope | rho, rho_mh_burden, omega_mh, omega_mh_burden |
| direct_only | direct_gi_to_mh_coupling_slope | rho, rho_mh_burden |
| mediated_only | mediated_gi_to_mh_coupling_slope | omega_mh, omega_mh_burden |
| reverse | reverse_coupling_slope | psi, omega_gi |

Each has a matching Spearman and transition count. Reverse direct and mediated
ablations are additionally reported using the same function's direction/mode
arguments. Forward prediction is the MH burden head (short-horizon symptom mean
fallback). Reverse prediction is the GI symptom mean, **not** the GI burden head:
the existing reverse ablator intentionally leaves `psi_gi_burden` and
`omega_gi_burden` intact. Raw parameters, including those heads, are secondary
diagnostics. Mediated parameters can act on both GI- and MH-support interactions;
the simulator activates the destination-support interaction only.

Let x = full prediction minus prediction with selected parameter groups zeroed,
and y = signed observed next-minus-previous destination burden. Existing slope is
`sum((x-mean(x))*(y-mean(y))) / sum((x-mean(x))**2)`, an OLS slope with intercept.
Spearman correlates average-tie ranks of x and y. Insufficient pairs, near-zero
denominator, or constant ranks return zero under the existing implementation.
Transitions with source burden <=1e-12 are excluded; **training transition weights
are not applied to this evaluation**. Metrics cover all eligible transitions,
including early partial histories, preserving native evaluation semantics.

One-step mode's `coupling_slope` aliases the combined explicit ablation. In
`lagged_direction` mode the repository instead uses its future-window directional
metric; that mode is deliberately not enabled. The older `_coupling_pair_metrics`
removes source symptoms/history and measures a broader response, including other
history mechanisms. It is not substituted for explicit parameter ablation here.

Simulator coefficients are logit-scale structural multipliers; the reported
slope is an association of observed changes with probability-scale prediction
ablations. Neither its magnitude nor its sign is coefficient recovery. Persistence,
observational food choice, shared context, hidden nuisances, and sigmoid saturation
affect it. A small ablation response variance can make the slope enormous.
Spearman alone also cannot establish a mechanism's existence.

For a meaningful supplemental comparison, the benchmark removes the same SCM
mechanisms on the **same factual states, foods and exogenous noise**, then compares
oracle and model probability responses. Reports include mean signed/absolute
responses, variance, response MAE, rank correlation and positive/nonzero fractions,
both across all transitions and after full history warmup. Null truth has exactly
zero oracle response. Inspect fitted null response magnitude, correct destination,
and direct/mediated separation across scenarios; do not interpret a large slope as
strong recovery. Sigmoid nonlinearity means direct plus mediated responses need
not equal the combined response. No automatic statistical significance or recovery
pass/fail threshold is claimed from one seed.

Latent history features can absorb cross-domain relationships outside explicit
coupling parameters. Native initialization has positive rho/psi defaults and
nonzero pathway priors. Native class weights and auxiliary losses targeting
observed burden change need not optimize causal mechanism recovery. These are
properties the benchmark exposes, not changes it silently removes.

## Weight and cohort diagnostics

`model._coupling_transition_weight` gives full weight when absolute GI change is
>=0.1 OR max(previous GI burden,next GI burden)>=0.1; otherwise weight is 0.25.
The wrapper invokes this actual function and reports both condition fractions,
full/downweighted counts, and separate evaluation eligibility. It also reports
burden means, absolute change, severity ranges and threshold prevalence. Synthetic
labels carry no inferred-label flags, so both domain label weights are 1.
After-warmup weight counts are provided separately. A high full-weight fraction
does not alone guarantee causal identifiability or large GI changes.

`COHORT_HEADS` remains nhanes/ai4fooddb/ai4fooddb_temporal/ibs_multi_omics/flaredown.
The benchmark chooses the existing neutral fallback (option B): `synthetic::` IDs,
only `synthetic_context`, no real-cohort flags. `_split_cohort_key` and
`_cohort_from_context` fall back to nhanes, but offsets are disabled. No synthetic
cohort head is introduced. `_temporal_proxy_risk` requires the AI4FoodDB temporal
flag and proxy blending also requires `use_temporal_proxy`; both are absent.
The temporal action-evaluation prefix branch also does not match synthetic IDs.
Do not mix this benchmark with real cohorts in the same fit or split call.

## Exact primary model configuration

`benchmark_components()` explicitly sets every current `ModelComponentConfig`
field. Enabled: compound, family, pathway, symptom history, context, recurrence,
cross-domain coupling (`both`), latent patient state, distributed lags. Disabled:
cohort offsets, temporal proxy, patient warmup, meta policy, patient effects,
positive coupling constraints. Patient prior scale=0.5 (inactive), fixed coupling
coefficient=None, adaptive coupling loss weight=0.01 (inactive).

`FitConfig`: epochs=40, learning_rate=0.001, prior_strength=0.02,
l1_cross_domain=0.0005, pathway_prior_strength=0.1, pathway_lr_scale=0.25,
compound_weight_lr_scale=0, direct_coupling_weight=0.5,
conditional_mh_coupling_weight=0.35, coupling_target_mode=one_step_delta,
coupling_horizon=1, coupling_deadzone=0.05, coupling_baseline_mode=current,
coupling_direction_scale=8, coupling_aux_reg_weight=0. No coupling warmup epochs,
patient adaptation, shuffling, early stopping, or test-based selection.

`model_config.json` records these exact effective settings, active native loss
constants, Python version, and SHA256 hashes of model/evaluation/schema/graph and
synthetic source files. `model.json` saves the fitted model. The simulator config
records master seed, distribution endpoints, global coupling, and food effects.
Same configuration/seed regenerates the same trajectories; retain source hashes
and environment for exact fitted-model reproducibility across code revisions.

## Observed/oracle separation and counterfactuals

`observed.json` contains only native schema fields. `oracle.json` contains sampled
patient nuisances, full behavior probabilities, selected probabilities, realized
GI/MH noises, state/context references, seed/configuration and structural truth.
`food_mapping.json` records the deterministic foods/graph. Distribution endpoints
are in `simulator_config.json`; sampled parameters are in `oracle.json`.

`assert_observed` uses strict type/key/vocabulary allowlists on symptoms, context,
foods and metadata before saving, splitting or fitting. `load_observed` rejects
extra serialized fields instead of ignoring them. Tests inject oracle fields into
context, food metadata and serialized trajectories and verify rejection. This
protects the benchmark entry points; the repository's general-purpose trajectory
schema remains extensible for its real datasets. Do not disable Python assertions
with `python -O` when using these validation entry points.

```python
from digest.synthetic import SimulatorConfig, generate_dataset
from digest.synthetic.foods import food_library
from digest.synthetic.oracle import counterfactual

data = generate_dataset(SimulatorConfig())
pid = data.observed[0].patient_id
record = data.transitions[pid][20]
potential_outcomes = {
    food.food_id: counterfactual(data.config, data.patients[pid], record, food)
    for food in food_library()
}
```

All calls reuse the identical immutable noise/state/context record and patient
parameters. Earlier history is held factual; the first-order SCM has no additional
history argument. The factual action reproduces the observed target exactly.
Counterfactuals are returned as oracle outcomes; they are never appended to the
observed training dataset. The default harness does not persist a large table of
food counterfactuals. Mechanism-removal oracle comparisons are saved in results.

## Commands and artifacts

From repository root, without installing additional dependencies:

```bash
PYTHONPATH=src python scripts/generate_synthetic_gut_brain_dataset.py --output artifacts/synthetic-data --scenario combined --patients 100 --observations 50 --seed 2026
PYTHONPATH=src python scripts/run_synthetic_coupling_benchmark.py --output artifacts/synthetic-benchmark --patients 100 --observations 50 --epochs 40 --seed 2026
PYTHONPATH=src python -m pytest tests/test_synthetic.py -q
```

The benchmark regenerates each scenario directly into native trajectories and
fits from its observed split. For observed-only reuse in another repository flow,
call `load_observed('.../observed.json')`. Select any subset with
`--scenarios null direct mediated combined bidirectional`. Default includes reverse
as well. No real data paths or model artifacts are required.

Each scenario saves observed.json, oracle.json, simulator_config.json,
food_mapping.json, split_manifest.json, model_config.json, model.json, and
results.json. The root summary.json compares held-out scenario results. The
generation-only command additionally saves/prints diagnostics.json.

## Actual smoke example (not a recovery validation)

Executed all six scenarios with seed 2026, 12 patients, 50 observations, two epochs:

```bash
PYTHONPATH=src python scripts/run_synthetic_coupling_benchmark.py --output /tmp/digest-synthetic-smoke --patients 12 --observations 50 --epochs 2
```

Example null test output (rounded):

```json
{
  "patients": 3,
  "total_transitions": 147,
  "usable_after_history_warmup": 105,
  "full_weight_transitions": 147,
  "downweighted_transitions": 0,
  "fraction_full_weight": 1.0,
  "fraction_delta_ge_threshold": 0.5306,
  "combined": {"coupling_slope": 40.5433, "coupling_spearman": 0.3461},
  "oracle_mean_response": 0.0,
  "model_mean_response": 0.002595
}
```

The large slope does not mean large coupling. The fitted mean response is small
but nonzero despite exact null truth. The combined non-null smoke case has oracle
mean response about 0.10199 versus fitted 0.00384: two epochs clearly do not show
magnitude recovery. All six test sets have 147 eligible/full-weight transitions,
105 fully warmed transitions, nonzero 14-day exposures and latent volatility on
all warmed transitions. The primary 100-patient/40-epoch commands above are
provided for substantive runs; smoke results do not establish scientific success.

## Signed patient adaptation for LLM recommendations

The recommendation benchmark now defaults to `--food-response-mode signed` and
`--llm-adapt-patients`. Signed mode searches response multipliers from -1.6 to
1.6 in steps of 0.2, including zero. These are effective model exposures, not
negative physical food doses. `--food-response-mode positive` restricts the
search to the former 0.4–1.6 grid. Both modes accumulate squared prediction
errors over at most 12 observed prefix transitions against a fixed prior penalty,
so additional evidence can outweigh shrinkage. The prior is estimated from
training patients only; a prefix without transitions uses its nearest grid value.

The LLM receives candidate risks and family contributions from the same adapted
model. `--no-llm-adapt-patients` selects the population predictor for the LLM.
The model-only population and adapted comparisons are still recorded separately.
Coupling metrics continue to evaluate the population model. Mistral stays frozen;
this adaptation estimates a patient response scale and does not fine-tune the LLM.
One shared scalar cannot recover arbitrary domain-specific patient effects or a
food-response pattern absent from the population predictor.

```bash
python scripts/run_synthetic_coupling_benchmark.py \
  --output artifacts/synthetic-benchmark-mistral-signed \
  --scenarios null --patients 100 --observations 50 --epochs 40 \
  --food-response-mode signed --llm-adapt-patients \
  --llm-model /home/ubuntu/RecurseMed-RAG/local_models/Mistral-Nemo-Instruct-2407-GPTQ
```

`model_config.json` records the response mode, LLM adaptation setting, and model
paths. Recommendation rows record the fitted scale, selection source, and LLM
rationale. `--resume` rejects mismatched or missing saved recommendation settings,
preventing reuse of older population-only LLM results for a signed-adaptation run.

### Train-calibrated shrinkage (v2)

The fixed-penalty procedure described above is superseded by
`train_calibrated_signed_v2`. Previously, training scales were shrunk toward 1.0
before computing their distribution. That produced a narrow prior, which pinned
validation/test scales near 1.0 even with consistent contrary evidence.

The new procedure estimates the population scale distribution from unregularized
training-patient fits. It selects a prior penalty strength from
0, 0.0001, 0.001, 0.01, and 0.05 using later observations of training patients.
For this calibration, the prior moments use only the first half of training
trajectories, and each candidate response scale uses only the 12 transitions
preceding the observation being predicted. After selecting the strength, prior
moments are refit from training patients. Validation/test patients and oracle
labels do not enter this calibration. The population predictor itself remains
trained on the original training split. These training calibration scores are
for model selection, not independent generalization estimates.

Without a supplied calibrated prior, the low-level patient fit defaults to no
penalty. Cold starts and exact loss ties select the grid value nearest the prior
mean, preventing negative endpoint selection when predictions carry no signal.
Saved configs include an adaptation version so `--resume` cannot reuse v1 results.

To check a saved model without retraining or loading Mistral:

```bash
python scripts/evaluate_synthetic_adaptation.py \
  --input artifacts/synthetic-benchmark-mistral-signed/null \
  --output artifacts/synthetic-benchmark-mistral-signed/null/adaptation_diagnostic_v2.json
```

This defaults to validation and saves observed next-step symptom RMSE and scale
counts for population predictions, the saved prior, and recalibrated adaptation.
On the saved 100-patient null run, validation RMSE changed from 0.168995 (saved
adaptation) to 0.167659. Negative scales occurred in 85/490 decisions; scale 1.0
occurred in 21/490, down from 482/490. This is a modest prediction improvement,
not an LLM recommendation result or proof of individual response recovery.

## Independent patient coefficients and working GPTQ inference (v3)

`--patient-adaptation coefficients` is now the benchmark default. The former
shared multiplier is available explicitly with `--patient-adaptation scale`.
For each symptom, v3 fits a separate intercept and one coefficient per compound
to `logit(observed severity) - logit(population prediction)`. Each recommendation
uses only the patient's earlier observations. Independent GI/MH coefficients can
correct different food responses, and the intercept absorbs baseline differences.
All available prefix observations are used; this replaces the scalar's 12-step
window. Corrected symptom means supply both burden scores and the LLM risks.

The population correction prior and ridge penalty are learned from training
patients only. Candidate penalties are 0.01, 0.1, 1, and 10; chronological
training-prefix predictions select the penalty by symptom MSE. Oracle rankings
are used for validation/evaluation only. Reported outputs now include GI and MH
next-step RMSE, top-food accuracy, oracle rank and regret, plus fitted coefficients.
The synthetic LLM receives all six candidate foods and explicit definitions of
GI/MH symptom risk. These changes do not fine-tune Mistral.

Saved-null evaluation (`coefficient_evaluation_v3.json`) found:

| Split / metric | Population | Coefficients |
| --- | ---: | ---: |
| Validation accuracy | 49.39% | 61.63% |
| Validation regret | 0.02312 | 0.01259 |
| Validation GI / MH RMSE | 0.17919 / 0.15808 | 0.08334 / 0.08400 |
| Test accuracy | 48.78% | 47.76% |
| Test regret | 0.02045 | 0.01337 |
| Test GI / MH RMSE | 0.16351 / 0.16467 | 0.08838 / 0.09203 |

Thus prediction error and regret improve substantially, but exact optimal-food
accuracy does not improve on test. These are model-selected recommendations;
LLM smoke checks are a separate artifact, not an LLM accuracy benchmark.

GPTQ loading requires GPTQModel as well as Optimum. The original `QuantizeConfig`
NameError arose with no GPTQModel backend installed. Install with:

```bash
python -m pip install '.[llm-gptq]' --no-build-isolation
```

The loader uses the Triton backend so inference does not require a local
`nvcc`/`CUDA_HOME` compiler installation. This machine was verified with
GPTQModel 7.4.0, Optimum 2.3.0, Transformers 5.17.0, PyTorch 2.14.0,
torchvision 0.29.0, Triton 3.8.0, and NumPy 2.2.6. GPTQModel installed the pinned
NumPy version as a dependency. The tokenizer retains `fix_mistral_regex=True`.
Requested LLMs are checked before training. Failed loading, generation, or invalid
choices now stop the run instead of silently completing with model-only results.

Re-evaluate a saved checkpoint without training again (validation by default;
add `--splits validation test` for both):

```bash
python scripts/evaluate_synthetic_recommendations.py \
  --input artifacts/synthetic-benchmark-mistral-signed/null \
  --output artifacts/synthetic-benchmark-mistral-signed/null/recommendations_v3.json \
  --llm-model /home/ubuntu/RecurseMed-RAG/local_models/Mistral-Nemo-Instruct-2407-GPTQ
```

For a quick, real three-prefix LLM generation check:

```bash
python scripts/check_synthetic_llm.py \
  --input artifacts/synthetic-benchmark-mistral-signed/null \
  --llm-model /home/ubuntu/RecurseMed-RAG/local_models/Mistral-Nemo-Instruct-2407-GPTQ \
  --output artifacts/synthetic-benchmark-mistral-signed/null/mistral_smoke_v3.json
```

## Joint-burden ranking and hierarchical recommendation head (v4)

The benchmark now uses `--patient-adaptation hierarchical` by default. Explicit
`--patient-adaptation coefficients` retains the v3 residual model; `scale` also
remains available. The population model and its coupling-ablation calculations
are unchanged by this recommendation correction.

Two problems affected optimal-food accuracy:

1. The generic recommender's anchor-family retention penalty changed the food
   objective, while oracle scoring used only equally weighted GI/MH burden.
   Synthetic evaluations now set `use_anchor_delta_objective=False`; predictions
   still receive the complete available history. The generic recommender keeps
   its existing default behavior.
2. Residual adaptation fitted an intercept and independent food coefficients,
   without adjusting the correction for previous symptoms and context or sharing
   coefficient information across heads. A short observational history can then
   produce noisy food rankings even when factual prediction RMSE improves.

The new **separate recommendation head** fits logit observed severity to an
intercept, compound doses, previous symptom severities, observed context and
compound-by-previous-symptom interactions. A joint Gaussian coefficient prior
is learned across training patients and heads by 30 fixed empirical-Bayes EM
iterations, including a fitted observation-noise variance. A held-out patient's
posterior uses only the observed prefix before the target transition. Vocabulary
comes from the graph/model and observed training contexts. No structural
coefficients, latent patient parameters, oracle outcomes or test labels enter
fitting. Oracle scoring happens after food selection. Predictions use posterior
mean coefficients; they are not full posterior predictive integration.

This is a recommendation architecture change, not evidence that the existing
population model now recovers coupling accurately. Results identify the method
as `hierarchical`; old residual adaptation remains available for comparison.
Resume versioning rejects mixing old and new recommendation settings.

### Frozen-checkpoint evaluation, seed 2026

On the saved `synthetic-benchmark-mistral-v3` population checkpoints, with the
original splits, all six candidate foods and all transitions (including cold
starts), without an LLM:

| Scenario | Old adapted validation accuracy | New validation accuracy | Old adapted test accuracy | New test accuracy | Old test regret | New test regret |
|---|---:|---:|---:|---:|---:|---:|
| null | 61.63% | 78.16% | 47.76% | 72.04% | 0.013369 | 0.003659 |
| direct | 59.39% | 74.69% | 42.55% | 72.45% | 0.014396 | 0.003413 |

The objective correction alone, with the old coefficient prior, reached 70.00%
null and 68.78% direct **validation** accuracy. The hierarchical method was fixed
using training/validation work before evaluating the held-out test patients.
Each test score covers 20 patients and 980 transitions. This exceeds the 70%
target on these two saved scenarios; it is not a guarantee across seeds or other
scenarios. Repeated transitions within patients are not independent samples.

New results preserve the original benchmark files:

- `artifacts/synthetic-recommendation-v4/null/recommendations.json`
- `artifacts/synthetic-recommendation-v4/direct/recommendations.json`

Re-evaluate an existing checkpoint (validation only by default):

```bash
PYTHONPATH=src python scripts/evaluate_synthetic_recommendations.py \
  --input artifacts/synthetic-benchmark-mistral-v3/direct \
  --output artifacts/synthetic-recommendation-v4/direct/recommendations.json \
  --patient-adaptation hierarchical \
  --splits validation test
```

For a new full benchmark, use a new output directory and
`--patient-adaptation hierarchical`. No `--llm-model` is required. Neither oracle
labels nor the denominator of the exact-optimal-food accuracy metric changed.

## Optional temporal and latent-state recommendation variant

`--patient-adaptation hierarchical_temporal` adds the original model's history
feature machinery to the hierarchical recommendation head. The existing
`hierarchical` method and CLI default remain unchanged. This is a selectable
model variant; choose a separate output directory to preserve comparisons.

The variant calls the existing model helpers directly:

- `_history_feature_values`: symptom levels, trends, rolling means and time gaps.
- `_history_family_feature_values`: family exposure history and distributed
  family/pathway lags over 1, 2, 7 and 14 days, using the original graph and
  parameterized compound-to-family mappings.
- `_latent_patient_state_values`: recent symptom levels, volatility, GI/MH
  correlation and flare load. These are deterministic **observed-history
  summaries**, not oracle patient variables or an inferred hidden-state process.

The head appends these features to the existing design and adds candidate
compound-by-latent-summary interactions, so historical state can modify food
response as well as baseline risk. History-feature names, centering, scaling,
coefficient means/covariance and noise variance are fitted only from training
patients. Each held-out prediction and patient update uses the prefix before the
outcome. Missing history values use the original helpers' defaults; constant
training features use scale one. Priors carry a distinct version and cannot be
interchanged with plain hierarchical priors. Multi-step predictions feed their
own predicted states into history through the existing rollout wrapper.

This reuses original feature extraction, not the original population model's
learned coupling coefficients or its full prediction equation. It does not by
itself establish novelty or causal identification.

### Initial validation comparison

Using saved `artifacts/synthetic-benchmark-hierarchical-v4` null/direct
checkpoints, seed 2026, 70 training and 10 validation patients, 49 transitions
per patient, no LLM and no changes to scoring:

| Scenario | Plain accuracy | Temporal accuracy | Plain regret | Temporal regret | Plain GI/MH RMSE | Temporal GI/MH RMSE |
|---|---:|---:|---:|---:|---:|---:|
| null | 78.16% | 64.69% | 0.003562 | 0.009106 | 0.06676 / 0.07375 | 0.08157 / 0.08293 |
| direct | 74.69% | 62.04% | 0.004429 | 0.012177 | 0.06729 / 0.07932 | 0.08153 / 0.09109 |

The temporal variant is experimental: it **did not improve** these validation
results. The current simulator is first-order conditional on previous symptoms
and current context; adding many correlated historical features to short patient
histories can increase estimation error. This comparison does not establish how
it performs when true delayed exposure effects or persistent hidden state exist.
A separate memory-dependent benchmark and feature ablations are needed for that
claim. Test splits were not evaluated for this variant.

Results are saved separately in:

- `artifacts/synthetic-recommendation-temporal-v1/null/recommendations.json`
- `artifacts/synthetic-recommendation-temporal-v1/direct/recommendations.json`

Evaluate the optional variant without retraining the population checkpoint:

```bash
PYTHONPATH=src python scripts/evaluate_synthetic_recommendations.py \
  --input artifacts/synthetic-benchmark-hierarchical-v4/direct \
  --output artifacts/synthetic-recommendation-temporal-v1/direct/recommendations.json \
  --patient-adaptation hierarchical_temporal \
  --splits validation
```

For the full benchmark, use `--patient-adaptation hierarchical_temporal` with a
new `--output` directory. Continue using `hierarchical` for the current default.
