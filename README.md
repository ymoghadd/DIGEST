# GBDT

Python implementation of the Gut-Brain Diet Twin (GBDT): a patient-specific,
mechanism-aware dietary recommendation system that connects foods to compounds,
compound families, gut-brain pathways, and joint GI / mental health symptom risk.

This implementation now includes:

- explicit domain objects for foods, symptoms, context, and patient histories
- dataset-backed loaders for FoodAtlas, FooDB, NHANES, AI4FoodDB, IBS multi-omics, and Flaredown using the local data roots, including a temporal AI4FoodDB path with FoodNExtDB meal labels
- a mechanistic knowledge graph abstraction with family and pathway priors
- a joint symptom risk model with signed GI/MH coupling, latent patient-state history features, distributed lag exposure features, regularized population training, and per-patient deviation heads
- a recommendation engine with counterfactual family attribution and online risk memory
- substitution suggestions and LLM prompt payload generation for recommendation delivery
- causal-analysis helpers for explicit intervention estimates and Rosenbaum-style sensitivity analysis
- a stronger evaluation module with held-out metrics, bootstrap confidence intervals, Wilcoxon-style paired tests, and ablation helpers
- lightweight proposal-aligned baseline proxies for comparison studies
- a proposal-aligned dataset catalog centered on FoodAtlas, FooDB, UK Biobank, NHANES, AI4FoodDB, IBS multi-omics, and Flaredown

It still does not implement:

- causal discovery or full do-calculus identifiability checks
- randomized or truly interventional validation, which is not possible from this repository alone
- a production LLM client or external serving integration
- full literature-faithful reproductions of every named external competitor architecture
- a deep recurrent network or fully Bayesian hierarchical model
- microbiome, bile acid, or food-image infrastructure, which are intentionally framed as future work

## Layout

- `src/gbdt/schemas.py`: core domain data structures
- `src/gbdt/data_sources.py`: dataset catalog, staging, and local FoodAtlas/FooDB/NHANES/AI4FoodDB/IBS/Flaredown loaders
- `src/gbdt/knowledge_graph.py`: food to family to pathway aggregation and mechanistic priors
- `src/gbdt/model.py`: joint GI/MH temporal risk model with latent state features, distributed lags, patient deviations, counterfactual family ablations, and adaptation
- `src/gbdt/causal.py`: intervention wrappers and sensitivity analysis helpers
- `src/gbdt/baselines.py`: proposal-aligned baseline model proxies
- `src/gbdt/recommender.py`: recommendation ranking, memory, and explanation layer
- `src/gbdt/evaluation.py`: train/validation/test splitting, ablations, confidence intervals, and significance utilities
- `tests/`: initial unit coverage

## Quick Start

```bash
python -m pip install -e .
python -m pytest
```

Example usage:

```python
from gbdt import (
    MechanisticKnowledgeGraph,
    build_population_model,
    evaluate_model,
    load_augmented_population_dataset,
    load_foodb_food_items,
)

foods = load_foodb_food_items(limit_foods=50)
trajectories = load_augmented_population_dataset(
    max_nhanes_patients=100,
    max_ai4fooddb_patients=50,
)
kg = MechanisticKnowledgeGraph.from_foodb_compounds("~/data/foodb_2020_04_07_json")
model = build_population_model(trajectories, kg)
summary = evaluate_model(trajectories[:20], model)

print(len(foods), summary)
```

CLI:

```bash
gbdt-stage-datasets
gbdt-stage-datasets --root ~/data --slug foodon --slug ai4fooddb
```

Direct-download datasets are fetched automatically. Access-restricted datasets are
given their own subdirectory under `~/data` with a `README.txt` containing the
retrieval instructions.

## Data Setup

Most scripts default to `ROOT_DATA_DIR=$HOME/data`. Use that layout, or
override `ROOT_DATA_DIR` when running a script. Individual dataset roots can
also be overridden with `AI4FOODDB_ROOT`, `FOODNEXTDB_ROOT`, `FOODB_ROOT`,
`FOODATLAS_ROOT`, `IBS_ROOT`, and `FLAREDOWN_ROOT`.

Install the package first:

```bash
python -m pip install -e .
```

Stage the public datasets that the loaders can fetch directly:

```bash
gbdt-stage-datasets --root $HOME/data --slug foodb --slug ai4fooddb
```

This creates `$HOME/data/foodb_2020_04_07_json` and
`$HOME/data/ai4fooddb` when the downloads are available. If you use a
different data root, pass the same root to scripts with `ROOT_DATA_DIR`.
For direct `python -m gbdt.analysis` calls, pass explicit roots with
`--ai4fooddb-root`, `--foodnextdb-root`, `--foodb-root`, `--foodatlas-root`,
`--nhanes-root`, and `--flaredown-root` as needed.

### AI4FoodDB Proxy Labels

Temporal AI4FoodDB training uses two local roots:

- AI4FoodDB root: `$HOME/data/ai4fooddb`
- FoodNExtDB root: `$HOME/data/foodnextdb/FoodNExtDB`

Place the extracted FoodNExtDB participant folders under the FoodNExtDB root.
Each participant folder should contain files named like:

```text
$HOME/data/foodnextdb/FoodNExtDB/<participant_id>/<participant_id>_timestamps.csv
$HOME/data/foodnextdb/FoodNExtDB/<participant_id>/<participant_id>_labeled_data.csv
```

The temporal loader creates proxy labels at load time; there is no separate
label-generation file to run. FoodNExtDB meal-image labels are collapsed to
daily food items, then mapped to proxy compounds such as fiber, sugar, fat,
water, alcohol, caffeine, sodium, protein, and carbohydrate. GI labels are
derived from lifestyle priors plus daily food compounds, activity, sleep,
stress, and glucose variability. The mental-health target is the daily stress
stream thresholded into `stress_level`. Missing streams are represented with
missingness indicators, so the loader can still build trajectories when some
daily streams are absent.

You can verify that the temporal proxy-label dataset loads by running a small
AI4FoodDB-only analysis:

```bash
python -m gbdt.analysis \
  --output-dir $HOME/data/gbdt_ai4fooddb_temporal/smoke_test \
  --ai4fooddb-only \
  --temporal-ai4fooddb \
  --epochs 1 \
  --max-ai4fooddb-patients 10 \
  --skip-report \
  --skip-plots
```

### IBS Multi-Omics Proxy Labels

Place the IBS multi-omics Excel workbooks under:

```text
$HOME/data/IBS_multi_omics
```

The loader expects these workbook names:

```text
Supplementary data II source data NMR metabolomics.xlsx
Supplementary data III source data GC-MS biopsy.xlsx
Supplementary data IV source data Tryptophan metabolomics.xlsx
Supplementary data V source data bile acid metabolomics.xlsx
Supplementary data VI Cytokines.xlsx
```

IBS proxy labels are also created at load time. The loader merges metabolomics
and cytokine features by patient/sample aliases, scales compound features, and
uses cohort subtype, flare markers, inflammatory features, and
tryptophan-related features to create GI proxy labels and a binary
`stress_level` mental-health proxy. IBS has no explicit meal logs; each sample is
represented as an omics-derived pseudo-food item for transfer and proxy-task
recovery.

Write a patient-level train/validation/test manifest before IBS training or
evaluation:

```bash
python -m gbdt.data_sources \
  --write-ibs-split-manifest $HOME/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root $HOME/data/IBS_multi_omics \
  --ibs-train-ratio 0.7 \
  --ibs-validation-ratio 0.15 \
  --ibs-seed 0
```

### Flaredown Data

Place the Flaredown export at:

```text
$HOME/data/FlareDown.csv
```

Flaredown uses observed self-tracked GI and mental-health symptom entries, not
proxy labels. The Flaredown scripts split patients internally unless a transfer
or comparison command says otherwise.

`load_augmented_population_dataset()` performs cohort pooling, not patient-level
record linkage. NHANES and AI4FoodDB are harmonized into the same
`PatientTrajectory` schema using overlapping demographic, lifestyle, sleep,
activity, and symptom fields.

There are two AI4FoodDB loader modes in this repository:

1. `load_ai4fooddb_population_dataset()`: a coarse, non-temporal two-visit
   loader that represents diet as proxy exposures derived from broad lifestyle
   and intervention fields. It does not ingest DS3 / FoodNExtDB meal labels.
2. `load_ai4fooddb_temporal_population_dataset()`: a day-level loader that
   uses FoodNExtDB meal-image labels for food names, derives GI proxy targets
   from the available longitudinal streams, and uses observed daily stress as
   the mental-health label. Treat this loader as weak supervision / proxy-task
   pretraining rather than clean outcome validation.

To train, validate, and test on temporal AI4FoodDB only, with the built-in
0.7 / 0.2 / 0.1 patient split and artifact export (`summary.json`,
`test_recommendations.json`, plots, loss logs, and model checkpoint), use:

```bash
python -m gbdt.analysis \
  --output-dir $HOME/data/gbdt_ai4fooddb_temporal/full_analysis \
  --ai4fooddb-only \
  --temporal-ai4fooddb \
  --epochs 40
```

If you want pooled NHANES + temporal AI4FoodDB instead, replace
`--ai4fooddb-only` with `--include-ai4fooddb`.

## Flaredown Core Training

The preferred dataset role assignment in this repository is now:

1. pretrain on temporal AI4FoodDB to learn structured food representations on a proxy task
2. fine-tune on Flaredown to learn observed trigger -> GI / MH dynamics
3. evaluate externally on IBS multi-omics as a proxy-task transfer check, not a substitute for observed-label validation

The default structural model activates compound, compound-family, and pathway
features together, with the temporal proxy disabled. On Flaredown, direct
compound features include normalized sparse `trigger_*` food indicators, while
family and pathway features provide progressively aggregated representations.
Use `--disable-compound-features` or `--disable-family-features` for explicit
representation ablations. The current
default predictive core is a population temporal logistic model: global
pathway and history effects are shared across patients, deterministic latent
patient-state summaries are computed from each patient's recent symptom history,
distributed lag features summarize recent family/pathway exposures over 1, 2, 7,
and 14 day windows. Gaussian-partial-pooled patient intercepts are opt-in and
cold-start evaluation is the default.

Cross-domain coupling is off by default. Directions are available only after
`--coupling on`. For the strict workflow, discover direction on residuals first
and pass an accepted coefficient through `--fixed-coupling-coefficient`; that
coefficient is imposed during training and is not updated by predictive loss.

Coupling itself is off by default. Use the explicit knob:

```bash
# Population baseline
python -m gbdt.analysis ... --coupling off

# Fixed GI-to-MH coupling after discovery and repeated-split acceptance
python -m gbdt.analysis ... --coupling on --cross-domain-direction gi_to_mh \
  --fixed-coupling-coefficient 0.12
```

Every summary records train/validation/test `residual_coupling_diagnostic`
results. This estimates within-patient residual-on-residual slopes after the
coupling-free temporal model. `coupling_prediction_contribution` compares the
fitted model with the same frozen parameters ablated. The repeated patient-split
gate is `scripts/evaluate_coupling_acceptance.py`.

### Population and patient model mathematics

The default model is a strict population logistic head:

\[
\operatorname{logit}\hat p_{iq,t+1}
=
\underbrace{b_q+\theta_q^\top x_{it}}_{\text{population model}}
.
\]

Cohort offsets and hierarchical patient effects are opt-in. With patient
effects enabled:

\[
\operatorname{logit}\hat p_{iq,t+1}=b_q+\theta_q^\top x_{it}+a_{i,q},
\qquad a_{i,q}\sim\mathcal N(0,\tau_q^2).
\]

The feature vector \(x_{it}\) may contain compound and family exposures,
pathway activations, same-domain recurrence, history summaries, distributed
family/pathway lags over 1, 2, 7, and 14 days, direct and mediated cross-domain
states, and decision-time context.

For GI symptom \(j\):

\[
\begin{aligned}
\eta^{GI}_{ij,t+1}
=\;&b^{GI}_j
+{\alpha^{GI}_j}^{\top}C_t
+{\beta^{GI}_j}^{\top}G_t
+{\gamma_j}^{\top}R^{GI}_{it}
+{\psi_j}^{\top}Z^{MH\rightarrow GI}_{it}\\
&+{\omega^{GI}_j}^{\top}M^{MH\rightarrow GI}_{it}
+{\delta^{GI}_j}^{\top}X^{GI}_{it}
+{\xi^{GI}_j}^{\top}P_t
+u^{GI}_{c(i),j}
+a^{GI}_{i,j},\\
\hat p^{GI}_{ij,t+1}
=\;&\sigma(\eta^{GI}_{ij,t+1}).
\end{aligned}
\]

For MH symptom \(k\):

\[
\begin{aligned}
\eta^{MH}_{ik,t+1}
=\;&b^{MH}_k
+{\alpha^{MH}_k}^{\top}C_t
+{\beta^{MH}_k}^{\top}G_t
+{\lambda_k}^{\top}R^{MH}_{it}
+{\rho_k}^{\top}Z^{GI\rightarrow MH}_{it}\\
&+{\omega^{MH}_k}^{\top}M^{GI\rightarrow MH}_{it}
+{\delta^{MH}_k}^{\top}X^{MH}_{it}
+{\xi^{MH}_k}^{\top}P_t
+u^{MH}_{c(i),k}
+a^{MH}_{i,k},\\
\hat p^{MH}_{ik,t+1}
=\;&\sigma(\eta^{MH}_{ik,t+1}).
\end{aligned}
\]

Separate GI and MH burden heads use the same structure with soft targets in
\([0,1]\). GI burden is the mean available GI symptom burden. MH burden uses
`sleep_disturbance`, `fatigue`, `appetite_change`, and
`concentration_difficulty` when available, otherwise all available MH items.

The so-called latent patient state is deterministic feature engineering, not a
learned hidden state. From recent burdens \(g_{i\tau}\) and \(m_{i\tau}\), it
computes smoothed levels, absolute-change volatility, recent flare load, and a
seven-observation GI/MH correlation. For example:

\[
h^{GI\text{-level}}_{it}
=\tfrac12g_{it}+\tfrac12\operatorname{mean}(g_{i,t-2:t}),
\]

\[
h^{GI\text{-vol}}_{it}
=\operatorname{mean}_{\tau=t-6}^{t-1}
\left|g_{i,\tau+1}-g_{i,\tau}\right|.
\]

These features receive population coefficients shared across patients; they do
not create a learned patient embedding.

The optional patient term \(a_{i,q}\) is a Gaussian-partial-pooled intercept:

\[
a_{i,q}\leftarrow a_{i,q}
-\eta\left[
w_{iqt}(\hat p_{iqt}-y_{iqt})
+\lambda_{\text{prior}}\tau_a^{-2}a_{i,q}
\right].
\]

`patient_effect_prior_scale` initializes each \(\tau_q\). After every epoch,
the implementation updates each symptom- and burden-specific variance using
the Laplace/empirical-Bayes step

\[
\tau_q^2\leftarrow\frac{1}{N_q}\sum_i(\hat a_{iq}^2+V_{iq}),
\qquad
V_{iq}\approx(\tau_q^{-2}+0.25n_{iq})^{-1}.
\]

Thus \(\tau_q\) is learned rather than remaining a fixed lookup penalty.
An unseen patient contributes \(a_{i,q}=0\) unless explicit online adaptation is
requested. Known-patient fit and cold-start generalization remain distinct.

Cohort offsets are off by default. Enable them only for a declared calibration
analysis with `--use-cohort-offsets`.

### Strict no-leakage experiment protocol

The analysis CLI now defaults to label-blind patient assignment and selection
mode. Selection mode trains on the training patients, selects checkpoints and
coupling using validation patients, and does not compute test metrics,
diagnostics, recommendation outcomes, or plots. Outcome-aware stratification is
available only through the explicit `--outcome-stratification` opt-in.

After all model and coupling decisions are frozen, add `--final-test` exactly
once to compute held-out test results. The summary records this policy under
`methodology.leakage_policy`.

Shared parameters use prior-centered updates:

\[
\theta_q\leftarrow\theta_q
-\eta\left[
w_{iqt}(\hat p_{iqt}-y_{iqt})x_{it}
+\lambda_{\text{prior}}(\theta_q-\theta_q^{(0)})
\right].
\]

Cross-domain blocks also receive epoch-level soft thresholding:

\[
\theta_{\text{cross}}\leftarrow
\operatorname{sign}(\theta_{\text{cross}})
\max\left(|\theta_{\text{cross}}|-\eta\lambda_1,0\right).
\]

### Adaptive coupling mathematics

`cross_domain_direction=adaptive` learns two transition-specific gates:

\[
r^{GI\rightarrow MH}_{it}
=\sigma\left({v^{GI\rightarrow MH}}^\top s_{it}\right),
\qquad
r^{MH\rightarrow GI}_{it}
=\sigma\left({v^{MH\rightarrow GI}}^\top s_{it}\right).
\]

The gate features contain current and three-observation mean GI/MH burdens,
burden changes, joint burden, burden difference, elapsed time, compound count,
and compound mass. Gates multiply both direct and mediated coupling features:

\[
\widetilde Z^{GI\rightarrow MH}_{it}
=r^{GI\rightarrow MH}_{it}Z^{GI\rightarrow MH}_{it},
\qquad
\widetilde M^{GI\rightarrow MH}_{it}
=r^{GI\rightarrow MH}_{it}M^{GI\rightarrow MH}_{it}.
\]

For horizon \(H\), labels are constructed from future mean burden:

\[
\Delta^{MH}_{it,H}
=\operatorname{mean}(m_{i,t+1:t+H})-m^{base}_{it},
\]

\[
z^{GI\rightarrow MH}_{it}
=\mathbf{1}\!\left[\Delta^{MH}_{it,H}>d\right],
\qquad
z^{MH\rightarrow GI}_{it}
=\mathbf{1}\!\left[\Delta^{GI}_{it,H}>d\right],
\]

where \(d\) is `coupling_deadzone`. The gate update is:

\[
v^d\leftarrow v^d
-\eta\lambda_{\text{adaptive}}
\left[
w_{it}(r^d_{it}-z^d_{it})s_{it}
+\lambda_{\text{prior}}(v^d-v^{d,(0)})
\right].
\]

`adaptive_coupling_loss_weight` is a gate learning-rate multiplier, not a
direct mixture weight in the prediction. It can move gate parameters while
leaving GI/MH predictions unchanged when cross-domain terms are small,
redundant, regularized away, or dominated by history and recurrence.

### Current Flaredown diagnostic finding

The horizon-2 experiments show that a GI→MH coupled-versus-ablated contrast can
predict a future-burden direction target, but not material incremental symptom
prediction. Across adaptive weights 0.01–0.10, test GI AUC stays near 0.633 and
test MH AUC near 0.374–0.375 while gate norms change substantially. See
[`ADAPTIVE_COUPLING_SWEEP_ANALYSIS.md`](ADAPTIVE_COUPLING_SWEEP_ANALYSIS.md).

A coupling diagnostic above chance does not establish causal direction or
incremental predictive value over recurrence, history, pathway, and patient
terms. Adaptive gating should remain an ablation until matched repeated
patient-split tests improve held-out predictive loss.

The MH result is the larger failure: representative validation MH AUC is about
0.87 while test MH AUC is about 0.37. This indicates severe split instability,
label/ranking mismatch, or effects that do not transfer to held-out patients.
Absolute Brier must be compared with a constant-prevalence Brier baseline;
imbalance can yield a small Brier score even when ranking is poor. MH ECE near
0.16 still indicates substantial calibration error.

Before adding coupling capacity:

1. evaluate a strict population-only model with patient effects and coupling
   disabled;
2. report prevalence, constant-prevalence Brier, patient-bootstrap intervals,
   and patient-level metric distributions;
3. verify MH label and prediction orientation;
4. repeat patient splits, not only model seeds;
5. compare full representation, pathway-only, history-only, and patient-effect-only
   ablations;
6. estimate coupling on residualized outcomes and add it to prediction only if
   it improves matched held-out predictive loss.

Pretrain on temporal AI4FoodDB:

```bash
python -m gbdt.analysis \
  --output-dir $HOME/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned \
  --ai4fooddb-only \
  --temporal-ai4fooddb \
  --epochs 40
```

Fine-tune the pretrained model on Flaredown with its built-in patient-level
0.7 / 0.15 / 0.15 split:

```bash
python -m gbdt.transfer \
  --pretrained-model $HOME/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --target-cohort flaredown \
  --flaredown-root $HOME/data/FlareDown.csv \
  --split-seed 0 \
  --model-seed 0 \
  --output-dir $HOME/data/flaredown/finetuned_from_ai4fooddb \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

Run the same Flaredown fine-tune across multiple model seeds while keeping the
patient split fixed:

```bash
python -m gbdt.transfer \
  --pretrained-model $HOME/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --target-cohort flaredown \
  --flaredown-root $HOME/data/FlareDown.csv \
  --split-seed 0 \
  --model-seeds 0,1,2 \
  --output-dir $HOME/data/flaredown/finetuned_from_ai4fooddb_multi_seed \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

This writes one run per seed under `model_seed_<seed>/` plus an aggregate
`multi_seed_summary.json` in the suite root.

If you want the full retrain + multi-seed fine-tune + IBS evaluation pipeline
in one command, use:

```bash
./scripts/run_coupling_v2_pipeline.sh
```

The script is parameterized through environment variables such as
`ROOT_DATA_DIR`, `MODEL_SEEDS`, `USE_LLM_TRAIN`, `PRETRAIN_EPOCHS`, and
`FINETUNE_EPOCHS`.

## Synthetic Recommendation Component Experiments

The validation-only comparison in
[`artifacts/expected-ground-truth-experiments-2026-09-29/`](artifacts/expected-ground-truth-experiments-2026-09-29/)
compares seven configurations on the same three patient splits. Each run uses 40
population-training epochs, 60 training patients, 20 validation patients and 20
patients reserved from all evaluation. The 2,940 pooled validation decisions
contain repeated patients across splits, so they are not independent cases.

The target is `expected_joint_burden_v2`: among the same six synthetic candidate
foods, select the food with the lowest expected 50% GI plus 50% MH burden,
integrating future Gaussian logit noise. Accuracy against the older
realized-noise winner is reported separately. This target change answers a
different recommendation question; rescored or rerun accuracy is not a model
gain over results produced using the previous labels. These are reused
validation results, not held-out test performance. The selected model has a
descriptive patient-cluster 95% interval of 77.45%–85.64%, unadjusted for model
selection.

### Results

| Configuration | Split 0 | Split 1 | Split 2 | Pooled accuracy | Expected regret |
|---|---:|---:|---:|---:|---:|
| Full reference | 78.88% | 81.94% | 77.76% | 79.52% | 0.001792 |
| No distributed lags and no latent state summaries | 80.00% | 82.76% | 78.78% | 80.51% | 0.001753 |
| No population history feature bundle | 80.31% | 83.57% | 81.12% | 81.67% | 0.001683 |
| No population history bundle or same-domain recurrence | 80.10% | 83.67% | 81.22% | 81.67% | 0.001677 |
| No history or recurrence, plus ranking refinement | **80.10%** | **83.78%** | **81.22%** | **81.70%** | **0.001677** |
| No history or recurrence, plus residual calibration gate | 80.10% | 83.67% | 81.22% | 81.67% | 0.001677 |
| No history or recurrence, plus ranking and gate | 80.10% | 83.78% | 81.22% | 81.70% | 0.001677 |

The manifest's tie-break selects `no_history_no_recurrence_ranking`. It ties the
ranking-plus-gate configuration on accuracy and regret. It gains one correct
decision over the unranked no-history/no-recurrence configuration, so this run
does not establish a meaningful ranking benefit. Calibration does not change
the result. The simpler unranked configuration performs essentially the same.

### What the configuration names mean

The reference population model uses all of the following. An ablation turns off
only the features named in its row; the food candidates, expected-outcome label,
patient splits, 40-epoch budget and recommendation adapter stay the same.

| Component | Role in this study |
|---|---|
| Direct compound features | Use candidate doses of `synthetic_c1` and `synthetic_c2` in the population symptom-risk model. |
| Family and pathway features | Aggregate compound doses through the synthetic compound → family → pathway graph into pathway/domain predictors. These features are deliberately synthetic, not biological validation. |
| Context features | Use the observed synthetic context when predicting the next GI/MH severity. |
| Symptom-history bundle | Adds summary and short-history symptom features, time/history features, latent-state summaries, and history-derived food/family exposure predictors. `use_symptom_history=False` gates this population-model feature bundle. |
| Latent patient-state summaries | Deterministic summaries of observed symptom history, not a learned latent-state model. They are enabled in the reference model and remain behind the history-bundle gate. |
| Distributed food-exposure lags | Represent past food exposures at multiple time lags. They are a separate switch from same-domain symptom recurrence. |
| Same-domain temporal recurrence | Lets previous GI values predict GI and previous MH values predict MH directly in the population model. |
| Cross-domain coupling | Lets GI predict MH and MH predict GI, directly and through candidate pathway support. The reference uses both directions. Previous symptom values for these coupling terms remain available in the ablations. |
| Patient random effects | Separate population-model patient intercept/deviation parameters. Disabled in all seven configurations. |
| Learned longitudinal state / transformer | Trainable sequence representation. Disabled in these runs; `use_latent_patient_state` means the deterministic summaries above, not this transformer. |
| Hierarchical residual patient adaptation | Separate recommendation layer fitted on training patients. At each decision it updates a patient's residual food-effect coefficients using only that patient's observed prefix. This remains on in every configuration, including the rows named “no history.” The adapter also uses the current previous symptoms and context. |

Thus “no history” means no population history-feature bundle; it does not mean
that a recommendation is made without the patient's observed history. The
hierarchical adapter uses that history, and the base model retains previous
symptoms for cross-domain coupling. “No recurrence” disables the direct
same-domain previous-symptom terms only.

### Ranking and calibration options

The ranking rows start from the same fitted population backbone and
train-only hierarchical residual prior as their unranked counterparts.
`ranking_weight=0.25` runs 20 training-only updates over pairwise comparisons:
the expected-oracle preferred food versus each other candidate. The implemented
`residual_margin` expression subtracts the population score gap from both its
predicted and target gaps, so those terms cancel algebraically. The current
two-head update also broadcasts a combined GI/MH gradient to both coefficient
heads. The archived runs reproduce that implementation; this comparison does
not validate it as a correct optimizer. Its one-decision difference should not
be treated as evidence of a reliable gain.

The calibration option fits a global residual gate on training patients and
uses it to scale patient-adaptation corrections. The regularization is 0.001.
It leaves the measured choices unchanged in this comparison. The combined row
uses both options.

Food 2 remains in the six-food choice set and appears in observed training and
validation meals, but it is never the lowest-expected-burden label in these
validation states. Therefore its validation recall is undefined, not zero, and
the reported classification macro metrics average the five classes with
positive ground-truth support. This distribution is a limitation of the
simulator scenario; it is not evidence of food-2 performance in states where it
is optimal.

The experiment report, all runs, split manifests and fitted winner bundles are
in [`artifacts/expected-ground-truth-experiments-2026-09-29/`](artifacts/expected-ground-truth-experiments-2026-09-29/).
The winner's PNG and JSON loss/performance diagnostics are in its `diagnostics/`
subfolder. The experiment-folder README describes the exact configurations and
commands for reproduction.

## Script Commands

Run shell scripts from the repository root after installing the package:

```bash
python -m pip install -e .
```

All scripts default to `ROOT_DATA_DIR=$HOME/data`. Override it, and any
other environment variable shown in a script header, by prefixing the command:

```bash
ROOT_DATA_DIR=/path/to/data MODEL_SEEDS=0,1,2 ./scripts/run_coupling_v2_pipeline.sh
```

If one dataset lives outside the main data root, override only that root:

```bash
ROOT_DATA_DIR=/path/to/data \
AI4FOODDB_ROOT=/mnt/ai4fooddb \
FOODNEXTDB_ROOT=/mnt/foodnextdb/FoodNExtDB \
FOODB_ROOT=/mnt/foodb_2020_04_07_json \
./scripts/run_ai4fooddb_proxy_coupling_study.sh
```

Available scripts:

| Script | Command | What it does |
| --- | --- | --- |
| Primary Flaredown + secondary IBS pipeline | `./scripts/run_primary_flaredown_secondary_ibs_pipeline.sh` | Pretrains on temporal AI4FoodDB, fine-tunes one Flaredown model, evaluates held-out Flaredown patients, optionally writes an IBS split, trains an IBS scratch baseline, and compares the Flaredown model on IBS. Use this for the clearest primary/secondary evaluation story. |
| Coupling v2 multi-seed pipeline | `./scripts/run_coupling_v2_pipeline.sh` | Runs temporal AI4FoodDB pretraining, multi-seed Flaredown fine-tuning, IBS split creation, per-seed IBS evaluation, and aggregate IBS comparison. Optional `RUN_COHORT_OFFSET_COMPARISON=1` adds with-vs-without cohort-offset suites. |
| Single-seed pretrain + Flaredown + IBS fine-tune | `./scripts/run_pretrain_flaredown_and_ibs.sh` | Pretrains temporal AI4FoodDB, fine-tunes and evaluates one Flaredown model, then fine-tunes and evaluates one IBS model on a patient split. This treats IBS as a fine-tuning target rather than only external evaluation. |
| Multi-seed directional coupling study | `./scripts/run_pretrain_flaredown_and_ibs_multi_seed.sh` | Runs a larger study across coupling directions (`both`, `gi_to_mh`, `mh_to_gi`, `none` by default), Flaredown model seeds, and IBS split seeds. Supports step gating with `START_STEP` and `END_STEP`. |
| Flaredown coupled vs no-coupling paired comparison | `./scripts/run_flaredown_coupled_vs_no_coupling.sh` | Trains coupled and no-coupling Flaredown multi-seed suites from the same pretrained model, compares matched seeds, and writes a paired aggregate JSON. |
| Flaredown cohort offsets vs no offsets | `bash scripts/run_flaredown_cohort_offsets_vs_no_offsets.sh` | Reuses or trains with-cohort-offset and no-cohort-offset Flaredown models, evaluates both on Flaredown and optionally IBS, then writes a metric delta report. Requires an IBS split manifest if `RUN_IBS_EVAL=1`. |
| Flaredown coupling uncertainty | `python scripts/eval_flaredown_coupling_uncertainty.py --suite-dir /path/to/flaredown_suite --flaredown-root $HOME/data/FlareDown.csv` | Runs eval-only patient bootstrap and transition permutation uncertainty estimates for explicit coupling and cross-domain dependence metrics from a Flaredown multi-seed suite. |
| AI4FoodDB proxy-label coupling study | `./scripts/run_ai4fooddb_proxy_coupling_study.sh` | Trains, validates, and tests temporal AI4FoodDB proxy-label models across `both`, `gi_to_mh`, `mh_to_gi`, and `none`, then writes result tables and visualizations from the best validation checkpoints. |
| IBS proxy-label coupling study | `./scripts/run_ibs_proxy_coupling_study.sh` | Optionally pretrains on temporal AI4FoodDB, fine-tunes IBS multi-omics proxy-label models across coupling directions, evaluates held-out test patients from the selected best checkpoints, and writes aggregate visualizations. |
| Flaredown separate coupling study | `./scripts/run_flaredown_coupling_study.sh` | Trains, validates, and tests Flaredown from scratch as a separate observed-label suite across the same coupling directions and optional meta-coupling policy. |

Useful examples:

```bash
# Recommended primary story: Flaredown is primary, IBS is secondary external validation.
./scripts/run_primary_flaredown_secondary_ibs_pipeline.sh

# Skip IBS scratch baseline but still evaluate the Flaredown model externally.
RUN_IBS_SCRATCH=0 ./scripts/run_primary_flaredown_secondary_ibs_pipeline.sh

# Full coupling-v2 multi-seed pipeline, reusing an existing AI4FoodDB pretrain.
RUN_PRETRAIN=0 MODEL_SEEDS=0,1,2 ./scripts/run_coupling_v2_pipeline.sh

# Coupled-vs-no-coupling paired Flaredown comparison.
PRETRAIN_MODEL_PATH=$HOME/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_v2/best_model.json \
  ./scripts/run_flaredown_coupled_vs_no_coupling.sh

# Directional coupling ablation, Flaredown steps only.
START_STEP=2 END_STEP=3 COUPLING_VARIANTS=both,gi_to_mh,mh_to_gi,none \
  ./scripts/run_pretrain_flaredown_and_ibs_multi_seed.sh

# Bootstrap/permutation uncertainty for a completed Flaredown suite.
python scripts/eval_flaredown_coupling_uncertainty.py \
  --suite-dir $HOME/data/flaredown/finetuned_from_ai4fooddb_coupling_v2_multi_seed \
  --flaredown-root $HOME/data/FlareDown.csv \
  --resamples 500 \
  --permutations 1000

# Focused proxy-label studies without Flaredown.
./scripts/run_ai4fooddb_proxy_coupling_study.sh
./scripts/run_ibs_proxy_coupling_study.sh

# Separate Flaredown train/validation/test suite.
./scripts/run_flaredown_coupling_study.sh

# Ablate learned per-transition coupling selection.
USE_META_COUPLING_POLICY=1 ./scripts/run_ai4fooddb_proxy_coupling_study.sh
USE_META_COUPLING_POLICY=1 ./scripts/run_ibs_proxy_coupling_study.sh
USE_META_COUPLING_POLICY=1 ./scripts/run_flaredown_coupling_study.sh
```

## Train, Validate, and Test by Dataset

Each study script below performs a patient-level train/validation/test workflow.
Training writes epoch loss logs and checkpoints, validation selects the best
checkpoint, and test metrics are written from that selected checkpoint. The
default split is 0.7 / 0.2 / 0.1 for `gbdt.analysis` runs and 0.7 / 0.15 /
0.15 for IBS transfer runs. For a single-dataset `gbdt.analysis` run, use
`--dataset` to choose exactly one cohort:

```bash
python -m gbdt.analysis --dataset flaredown --flaredown-root $HOME/data/FlareDown.csv --output-dir $HOME/data/flaredown/single_run
python -m gbdt.analysis --dataset ai4fooddb_temporal --output-dir $HOME/data/gbdt_ai4fooddb_temporal/single_run
python -m gbdt.analysis --dataset ibs_multi_omics --ibs-root $HOME/data/IBS_multi_omics --output-dir $HOME/data/ibs_multi_omics/single_run
```

A single `--cross-domain-direction` value trains one model. To run `both`,
`gi_to_mh`, `mh_to_gi`, and `none` across horizons, use the coupling study
scripts below.

AI4FoodDB proxy-label study:

```bash
ROOT_DATA_DIR=$HOME/data \
COUPLING_VARIANTS=both,gi_to_mh,mh_to_gi,none \
COUPLING_HORIZONS=0,2,4,8 \
EPOCHS=40 \
./scripts/run_ai4fooddb_proxy_coupling_study.sh
```

Important outputs:

- `$HOME/data/gbdt_ai4fooddb_temporal/proxy_coupling_study/horizon_<horizon>/<variant>/summary.json`
- `$HOME/data/gbdt_ai4fooddb_temporal/proxy_coupling_study/horizon_<horizon>/<variant>/best_model.json`
- `$HOME/data/gbdt_ai4fooddb_temporal/proxy_coupling_study/horizon_<horizon>/<variant>/test_recommendations.json`

IBS multi-omics proxy-label study:

```bash
ROOT_DATA_DIR=$HOME/data \
IBS_ROOT=$HOME/data/IBS_multi_omics \
COUPLING_VARIANTS=both,gi_to_mh,mh_to_gi,none \
COUPLING_HORIZONS=0,2,4,8 \
IBS_SPLIT_SEEDS=0,1,2 \
PRETRAIN_EPOCHS=40 \
FINETUNE_EPOCHS=20 \
./scripts/run_ibs_proxy_coupling_study.sh
```

This script first pretrains an AI4FoodDB temporal proxy model unless
`RUN_PRETRAIN=0` is set. To reuse an existing pretrain:

```bash
RUN_PRETRAIN=0 \
PRETRAIN_MODEL_PATH=$HOME/data/gbdt_ai4fooddb_temporal/proxy_coupling_study_pretrain/best_model.json \
./scripts/run_ibs_proxy_coupling_study.sh
```

Important outputs:

- `$HOME/data/ibs_multi_omics/proxy_coupling_study/horizon_<horizon>/<variant>/split_seed_<seed>/patient_split_manifest.json`
- `$HOME/data/ibs_multi_omics/proxy_coupling_study/horizon_<horizon>/<variant>/split_seed_<seed>/summary.json`
- `$HOME/data/ibs_multi_omics/proxy_coupling_study/horizon_<horizon>/<variant>/split_seed_<seed>/best_model.json`
- `$HOME/data/ibs_multi_omics/proxy_coupling_study/horizon_<horizon>/<variant>/split_seed_<seed>/compare_ibs.json`
- `$HOME/data/ibs_multi_omics/proxy_coupling_study/horizon_<horizon>/<variant>/aggregate_compare.json`

Flaredown observed-label study:

```bash
ROOT_DATA_DIR=$HOME/data \
FLAREDOWN_ROOT=$HOME/data/FlareDown.csv \
COUPLING_VARIANTS=both,gi_to_mh,mh_to_gi,none \
COUPLING_HORIZONS=0,2,4,8 \
EPOCHS=40 \
./scripts/run_flaredown_coupling_study.sh
```

Important outputs:

- `$HOME/data/flaredown/separate_coupling_study/horizon_<horizon>/<variant>/summary.json`
- `$HOME/data/flaredown/separate_coupling_study/horizon_<horizon>/<variant>/best_model.json`
- `$HOME/data/flaredown/separate_coupling_study/horizon_<horizon>/<variant>/test_recommendations.json`

## Focused Proxy-Label Studies

For the current proxy-label setting, AI4FoodDB and IBS multi-omics are the
cleaner targets than Flaredown. Temporal AI4FoodDB has meal-level FoodNExtDB
labels and weak GI / stress proxy labels, so it directly matches the proxy
pretraining task. IBS multi-omics lacks meal logs but supplies an independent
longitudinal clinical proxy regime for checking whether learned GI / MH dynamics
transfer. Flaredown is useful for observed self-tracked symptom dynamics, but it
was not built for this specific proxy-label task: trigger entries are sparse and
user-defined, food identity is not standardized like FoodNExtDB, timestamps and
check-in cadence are irregular across users, and many records describe symptom
tracking rather than controlled diet-to-outcome transitions. That makes
Flaredown a noisier fit for the proxy-label coupling study than AI4FoodDB and
IBS.

In this repository, coupling means a learned cross-domain dependence between GI
and mental-health symptom processes. `gi_to_mh` lets previous GI burden,
GI-derived history state, and mediated GI pathway-support terms influence MH
risk; `mh_to_gi` lets previous MH burden and mediated MH pathway-support terms
influence GI risk; `both` enables both directions; `none` disables explicit
cross-domain terms. Coupling is used as model features plus auxiliary training
losses that compare predictions with and without the cross-domain history
signal. The dynamic setting uses `COUPLING_TARGET_MODE=lagged_direction`, which
learns whether the cross-domain signal predicts future symptom-burden direction
over `COUPLING_HORIZON` timestamps, and then uses that learned signal inside the
GI / MH risk predictions. Coupling coefficients are signed by default, so a
direction can learn protective or inverse associations as well as risk-increasing
associations.

The optional meta-coupling policy is enabled with
`--use-meta-coupling-policy` or `USE_META_COUPLING_POLICY=1` in the scripts.
It uses validation transitions to label which fixed coupling mode
(`both`, `gi_to_mh`, `mh_to_gi`, or `none`) has the lowest per-transition
prediction loss, fits a lightweight nearest-centroid selector on pre-decision
features, and then selects the coupling mode per future timestamp before making
GI / MH predictions. Treat this as an ablation: it can improve performance if
directionality varies by patient state, but it can also overfit small validation
sets.

The model now has symmetric burden heads for GI and MH. Reports include GI
burden MAE/RMSE and GI burden-delta MAE/RMSE alongside the existing MH
short-horizon burden and delta errors. Predictions also include deterministic
latent patient-state features from recent history and patient-specific deviation
heads when the patient id is present in training, evaluation, or adaptation.

Train and evaluate on Flaredown only from scratch if you want a non-transfer
baseline with the same observed-label cohort:

```bash
python -m gbdt.analysis \
  --output-dir $HOME/data/flaredown/full_analysis \
  --flaredown-only \
  --flaredown-root $HOME/data/FlareDown.csv \
  --epochs 40
```

## IBS External Validation

IBS remains the external clinical validation cohort. It is not treated as the
main food-supervision source because it lacks explicit per-meal food logs, but
it is useful for checking whether the learned GI <-> MH coupling transfers to an
independent longitudinal clinical regime.

Write the IBS patient-level split manifest:

```bash
python -m gbdt.data_sources \
  --write-ibs-split-manifest $HOME/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root $HOME/data/IBS_multi_omics \
  --ibs-train-ratio 0.7 \
  --ibs-validation-ratio 0.15 \
  --ibs-seed 0
```

Evaluate the Flaredown-fine-tuned model on the held-out IBS test split:

```bash
python -m gbdt.transfer_eval compare \
  --model $HOME/data/flaredown/finetuned_from_ai4fooddb/best_model.json \
  --split-manifest $HOME/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root $HOME/data/IBS_multi_omics \
  --output $HOME/data/IBS_multi_omics/flaredown_external_compare.json
```

Aggregate repeated compare outputs into one summary:

```bash
python -m gbdt.transfer_eval aggregate-compare \
  --compare $HOME/data/IBS_multi_omics/flaredown_external_compare_model_seed_0.json \
  --compare $HOME/data/IBS_multi_omics/flaredown_external_compare_model_seed_1.json \
  --compare $HOME/data/IBS_multi_omics/flaredown_external_compare_model_seed_2.json \
  --output $HOME/data/IBS_multi_omics/flaredown_external_compare_aggregate.json
```

If you still want the older direct AI4FoodDB -> IBS transfer path for
ablation purposes, it remains available:

```bash
python -m gbdt.transfer \
  --pretrained-model $HOME/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --target-cohort ibs_multi_omics \
  --split-manifest $HOME/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root $HOME/data/IBS_multi_omics \
  --output-dir $HOME/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

Train the IBS-only scratch baseline on the same patient split:

```bash
python -m gbdt.transfer_eval scratch \
  --pretrained-model $HOME/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --split-manifest $HOME/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root $HOME/data/IBS_multi_omics \
  --output-dir $HOME/data/IBS_multi_omics/scratch_on_ibs_split \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

Audit which manifest patients were dropped by the IBS loader because they did
not yield usable trajectories:

```bash
python -m gbdt.transfer_eval audit \
  --split-manifest $HOME/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root $HOME/data/IBS_multi_omics \
  --output $HOME/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/dropped_patient_audit.json
```

Bootstrap confidence intervals on the held-out IBS test set for a trained model:

```bash
python -m gbdt.transfer_eval bootstrap \
  --model $HOME/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/best_model.json \
  --split-manifest $HOME/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root $HOME/data/IBS_multi_omics \
  --output $HOME/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/test_bootstrap_ci.json \
  --resamples 200 \
  --seed 0
```

Run a multi-seed fine-tuned-vs-scratch suite:

```bash
python -m gbdt.transfer_eval suite \
  --pretrained-model $HOME/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --ibs-root $HOME/data/IBS_multi_omics \
  --output-dir $HOME/data/IBS_multi_omics/multi_seed_suite \
  --seeds 0,1,2 \
  --use-llm \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

Key outputs:

- AI4FoodDB pretraining summary: `$HOME/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/summary.json`
- Flaredown fine-tuning summary: `$HOME/data/flaredown/finetuned_from_ai4fooddb/summary.json`
- Flaredown from-scratch summary: `$HOME/data/flaredown/full_analysis/summary.json`
- IBS external comparison: `$HOME/data/IBS_multi_omics/flaredown_external_compare.json`
- IBS direct-transfer summary: `$HOME/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/summary.json`
- IBS scratch summary: `$HOME/data/IBS_multi_omics/scratch_on_ibs_split/summary.json`
- IBS dropped-patient audit: `$HOME/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/dropped_patient_audit.json`
- IBS bootstrap confidence intervals: `$HOME/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/test_bootstrap_ci.json`
- Multi-seed suite summary: `$HOME/data/IBS_multi_omics/multi_seed_suite/suite_summary.json`
- Per-seed fine-tuned recommendation report: `$HOME/data/IBS_multi_omics/multi_seed_suite/seed_0/finetuned/test_recommendations.json`
- Per-seed scratch recommendation report: `$HOME/data/IBS_multi_omics/multi_seed_suite/seed_0/scratch/test_recommendations.json`

If you add `--use-llm`, the recommender will still score foods with the GBDT
model first, then ask a local OpenAI-compatible endpoint to choose among the
top model-ranked candidates using the structured risky/safe family memory,
habitual-food history, and substitution options. Without `--use-llm`, final
recommendation selection remains purely model-driven.

The default local endpoint configuration targets Ollama with `qwen3:8b`:

```bash
ollama pull qwen3:8b
ollama serve
```

Optional environment variables:

- `GBDT_LLM_BASE_URL` default: `http://127.0.0.1:11434/v1`
- `GBDT_LLM_API_KEY` optional for endpoints that require auth

## Direction

Useful next steps are:

1. strengthen FoodAtlas/FooDB entity alignment so NHANES meals map into the same chemical namespace
2. strengthen the current simple optimizer with minibatching, early stopping, and richer priors
3. replace baseline proxies with external-library reproductions where exact fidelity matters
4. connect the prompt layer to an actual LLM client and intervention logging workflow
