# Proposal: Mathematical and Methodological Interpretation of the Repository

## Executive Summary

This repository implements a mechanism-aware, patient-specific dietary modeling pipeline for joint gastrointestinal (GI) and mental-health (MH) symptom forecasting and recommendation. Its central idea is that foods should not be treated as isolated categorical tokens. Instead, foods are represented as biochemical exposures that propagate through a structured hierarchy:

\[
\text{Food} \rightarrow \text{Compounds} \rightarrow \text{Compound Families} \rightarrow \text{Gut-Brain Pathways} \rightarrow \text{Joint GI/MH Risk}.
\]

The repository operationalizes that hierarchy inside a temporal predictive system with three tightly connected objectives:

1. learn structured food representations from composition and ontology resources,
2. learn patient-level symptom dynamics from longitudinal cohorts,
3. use the resulting model for counterfactual recommendation, transfer learning, and causal-style intervention analysis.

At a high level, the repository is not merely a recommender. It is a sequential statistical model with a mechanistic prior, multi-cohort harmonization, transfer learning across observed-label and proxy-label regimes, and evaluation procedures designed to test discrimination, calibration, coupling fidelity, and robustness.

## Current Execution Methodology

The current repository workflow separates dataset roles so that claims are not overstated:

1. temporal AI4FoodDB is used for weakly supervised pretraining of food and context representations,
2. Flaredown is the primary observed-label cohort for trigger-to-symptom fine-tuning and held-out evaluation,
3. IBS multi-omics is used as a secondary external transfer check rather than as the main food-supervision source.

The most direct command for that methodology is:

```bash
./scripts/run_primary_flaredown_secondary_ibs_pipeline.sh
```

That script performs temporal AI4FoodDB pretraining, Flaredown fine-tuning, primary Flaredown held-out evaluation, and optional IBS external comparison with an IBS scratch baseline. The broader multi-seed implementation is:

```bash
./scripts/run_coupling_v2_pipeline.sh
```

The multi-seed pipeline repeats Flaredown fine-tuning across model seeds, evaluates each seed on the same IBS split, and aggregates the external comparison. This is the preferred path when reporting stability rather than a single point estimate.

The repository also includes ablation scripts for the main methodological risks:

- `./scripts/run_flaredown_coupled_vs_no_coupling.sh` tests whether explicit GI/MH coupling improves coupling fidelity without materially degrading prediction.
- `bash scripts/run_flaredown_cohort_offsets_vs_no_offsets.sh` tests whether cohort-specific offsets are helping calibration or masking transportability problems.
- `./scripts/run_pretrain_flaredown_and_ibs_multi_seed.sh` tests directional coupling variants (`both`, `gi_to_mh`, `mh_to_gi`, `none`) across multiple seeds and IBS splits.
- `python scripts/eval_flaredown_coupling_uncertainty.py --suite-dir <suite>` adds patient-level bootstrap intervals and transition-level permutation tests for coupling metrics.

This command structure mirrors the scientific claim hierarchy: first establish observed-label performance on Flaredown, then test whether the learned structure transfers to IBS, then use ablations and uncertainty estimates to judge whether coupling and cohort calibration are carrying meaningful signal.

## Problem Formulation

Let patient \(i\) be observed over times \(t = 1, \dots, T_i\). At each time step:

- \(F_{it}\) denotes the food or daily dietary exposure,
- \(C_{it}\) denotes a vector of compound-level exposures,
- \(G_{it}\) denotes compound-family exposures,
- \(P_{it}\) denotes pathway activations,
- \(X_{it}\) denotes contextual covariates,
- \(Y^{GI}_{it}\) denotes GI symptom severities,
- \(Y^{MH}_{it}\) denotes MH symptom severities.

The modeling target is the one-step conditional distribution

\[
p\!\left(Y^{GI}_{it}, Y^{MH}_{it} \mid F_{it}, Y^{GI}_{i,t-1}, Y^{MH}_{i,t-1}, X_{it}, H_{i,t-1}\right),
\]

where \(H_{i,t-1}\) is the observed patient history up to time \(t-1\).

The repository treats this as a structured sequential prediction problem with causal interpretation at the level of explicit food interventions:

\[
p\!\left(Y_{it} \mid do(F_{it}=f), Y_{i,t-1}, X_{it}, H_{i,t-1}\right).
\]

## Data Assets and Their Roles

### 1. FooDB

FooDB serves as the primary food composition layer. It provides food-level compound and nutrient information, enabling the construction of

\[
C_{it} = (c_{it1}, \dots, c_{itM}),
\]

where each coordinate corresponds to a compound or nutrient exposure associated with the selected food.

In the methodology, FooDB is the principal source for quantitative food composition and the main bridge from food identity into biochemically meaningful exposure vectors.

### 2. FoodAtlas

FoodAtlas is used as the biochemical and graph-enrichment layer. Its role is to strengthen mappings between food entities, chemicals, chemical groups, and disease-relevant relations. In methodological terms, it sharpens the prior map

\[
W_{CF}: \text{compound} \rightarrow \text{family},
\]

especially when a direct nutrient-only mapping would be too coarse.

FoodAtlas therefore enriches the mechanistic layer rather than serving as a primary supervised cohort.

### 3. NHANES Dietary Recall + Bowel Health

NHANES contributes a population-scale epidemiologic cohort with dietary recall, bowel-health questionnaires, depression-related items, and demographic/lifestyle covariates. It is used to create harmonized patient trajectories with:

- short-horizon diet exposure,
- GI symptom labels,
- MH symptom labels,
- contextual covariates.

Methodologically, NHANES supplies broad population variation and serves as one source of pooled cohort training, especially for learning population-level priors and baseline associations.

### 4. AI4FoodDB

AI4FoodDB appears in two distinct roles.

#### Coarse longitudinal mode

In its coarse mode, AI4FoodDB is used as a low-resolution longitudinal cohort with proxy dietary exposures derived from lifestyle and intervention fields. This mode supports pooled cohort modeling but is weaker as a direct food-supervision source.

#### Temporal daily mode with FoodNExtDB meal labels

The temporal mode is the most important pretraining regime in the repository. Daily food labels from FoodNExtDB are aligned with day-level streams such as:

- activity,
- sleep,
- stress,
- heart-rate variability,
- glucose traces.

This produces day-level sequences

\[
\{(F_{it}, X_{it}, Y_{it})\}_{t=1}^{T_i},
\]

where food exposure is temporally explicit, GI outcomes are partially inferred proxy targets, and mental-health supervision is primarily observed daily stress. The repository uses this temporal dataset mainly for representation learning and proxy-task pretraining, not as the final observed-label benchmark.

### 5. Flaredown

Flaredown is the principal observed-label fine-tuning cohort. It contains self-tracked check-ins linking foods, food-like triggers, context tags, treatments, weather markers, and symptom reports. Within the repository’s methodology, Flaredown is used to learn:

- trigger-to-symptom associations,
- joint GI/MH longitudinal dynamics,
- patient-specific adaptation on observed symptom labels.

This is the most clinically direct source of observed trigger-to-outcome supervision in the repository.

### 6. IBS Multi-Omics

The IBS multi-omics dataset is used primarily for external transfer evaluation rather than primary dietary supervision. It contributes longitudinal metabolomic, bile-acid, cytokine, and related omics features. Because explicit per-meal dietary logs are limited, the repository treats this cohort as an external validation regime for transportability of the learned GI-MH coupling structure.

Its methodological role is therefore:

- out-of-domain testing,
- proxy-label transfer evaluation,
- assessment of whether learned coupling patterns survive under a different clinical observation process.

### 7. Additional Cataloged Resources

The repository also catalogs resources such as FoodOn, Open Food Facts, Reactome, and UK Biobank. These function as prospective expansion assets for ontology normalization, product metadata, pathway hierarchy, and large-scale external training or validation. They are part of the repository’s methodological horizon, even when not always central to the default training path.

## Cohort Harmonization

All supervised datasets are converted into a common trajectory schema. Formally, each patient becomes

\[
\mathcal{T}_i = \left\{(F_{it}, X_{it}, Y^{GI}_{it}, Y^{MH}_{it})\right\}_{t=1}^{T_i}.
\]

The key methodological choice is not patient-level linkage across datasets, but schema-level harmonization. That is, cohorts are pooled after mapping them into a shared state space:

\[
\mathcal{D} = \bigcup_{k=1}^{K} \mathcal{D}^{(k)},
\]

where each cohort \(k\) contributes trajectories expressed in the same abstract variables, even when the underlying measurements were originally heterogeneous.

This is statistically important because it converts cross-study heterogeneity into structured missingness and cohort effects rather than into incompatible data silos.

## Mechanistic Representation Layer

The core representation pipeline factorizes dietary exposure into intermediate biological structure.

### Compound-to-family aggregation

For food \(F\), let \(c_m(F)\) denote the amount of compound \(m\). Let \(w_{m \to g}\) denote the mapping weight from compound \(m\) to family \(g\). Then family exposure is

\[
G_g(F) = \sum_{m=1}^{M} c_m(F)\, w_{m \to g}.
\]

This creates interpretable latent exposures such as fiber-related, FODMAP-like, omega-3-like, polyphenol-like, stimulant-like, or inflammation-relevant families.

### Family-to-pathway aggregation

Let \(u_{g \to p}\) denote the influence of family \(g\) on pathway \(p\). Then pathway activation is

\[
P_p(F) = \sum_{g=1}^{G} G_g(F)\, u_{g \to p}.
\]

These pathways are abstractions of gut-brain mechanisms, including examples such as osmotic load, fermentation pressure, anti-inflammatory signaling, serotonin-related synthesis, HPA-axis regulation, or broader gut-brain signaling.

### Pathway-to-domain support

Let \(v_{p \to d}\) measure how pathway \(p\) contributes to domain \(d \in \{\text{GI}, \text{MH}\}\). Then domain support is

\[
S_d(F) = \sum_{p=1}^{P} P_p(F)\, v_{p \to d}.
\]

This does not replace prediction. Rather, it acts as a structured prior and feature block that constrains the predictive model toward biologically meaningful directions.

## Structural Symptom Model

The repository’s main predictive object is a joint one-step structural model for GI and MH symptoms.

For GI symptom \(j\), the latent score is of the form

\[
\eta^{GI}_{itj}
=
\beta^{GI}_{0j}
+ {\alpha^{GI}_j}^{\top} C_{it}
+ {\beta^{GI}_j}^{\top} G_{it}
+ {\gamma_j}^{\top} Y^{GI}_{i,t-1}
+ {\psi_j}^{\top} Y^{MH}_{i,t-1}
+ {\delta^{GI}_j}^{\top} X_{it}
+ {\zeta^{GI}_j}^{\top} P_{it}
+ b^{GI}_{j,\mathrm{cohort}(i)}.
\]

For MH symptom \(k\), the latent score is

\[
\eta^{MH}_{itk}
=
\beta^{MH}_{0k}
+ {\alpha^{MH}_k}^{\top} C_{it}
+ {\beta^{MH}_k}^{\top} G_{it}
+ {\lambda_k}^{\top} Y^{MH}_{i,t-1}
+ {\rho_k}^{\top} Y^{GI}_{i,t-1}
+ {\delta^{MH}_k}^{\top} X_{it}
+ {\zeta^{MH}_k}^{\top} P_{it}
+ b^{MH}_{k,\mathrm{cohort}(i)}.
\]

The corresponding probabilities are logistic:

\[
\Pr(Y^{GI}_{itj}=1 \mid \cdot) = \sigma(\eta^{GI}_{itj}),
\qquad
\Pr(Y^{MH}_{itk}=1 \mid \cdot) = \sigma(\eta^{MH}_{itk}),
\]

with

\[
\sigma(z)=\frac{1}{1+e^{-z}}.
\]

In addition, the repository models an MH burden summary:

\[
\eta^{B}_{it}
=
\beta^B_0
+ {\alpha^B}^{\top} C_{it}
+ {\beta^B}^{\top} G_{it}
+ {\lambda^B}^{\top} Y^{MH}_{i,t-1}
+ {\rho^B}^{\top} Y^{GI}_{i,t-1}
+ {\delta^B}^{\top} X_{it}
+ {\zeta^B}^{\top} P_{it}
+ b^{B}_{\mathrm{cohort}(i)},
\]

and

\[
\Pr(B^{MH}_{it}=1 \mid \cdot)=\sigma(\eta^B_{it}).
\]

### Interpretation of the latent score

The latent score is the unbounded linear predictor before it is converted into a probability. It is the model's internal risk signal for a given symptom at a given time step. The sigmoid then maps that score into the unit interval:

\[
\hat p = \sigma(\eta).
\]

This means:

- if \(\eta = 0\), then \(\hat p = 0.5\),
- if \(\eta > 0\), then \(\hat p > 0.5\),
- if \(\eta < 0\), then \(\hat p < 0.5\).

Each additive term shifts the score upward or downward. The latent score is therefore best interpreted as a decomposition of risk into baseline risk, food chemistry, mechanistic pathway activity, symptom persistence, cross-domain gut-brain coupling, context, and cohort-specific calibration.

### Variable definitions

The variables in the latent-score equations are:

- \(i\): patient index.
- \(t\): time index.
- \(j\): GI symptom index.
- \(k\): MH symptom index.
- \(\eta^{GI}_{itj}\): latent GI risk score for patient \(i\), time \(t\), symptom \(j\).
- \(\eta^{MH}_{itk}\): latent MH risk score for patient \(i\), time \(t\), symptom \(k\).
- \(\eta^B_{it}\): latent MH burden score for patient \(i\) at time \(t\).
- \(C_{it}\): compound-exposure vector derived from the current food or dietary exposure.
- \(G_{it}\): compound-family exposure vector formed by aggregating compounds into interpretable families.
- \(P_{it}\): pathway-activation vector formed by projecting family exposures into gut-brain pathway space.
- \(X_{it}\): context vector including demographics, cohort indicators, behavioral variables, and engineered history summaries.
- \(Y^{GI}_{i,t-1}\): previous GI symptom vector.
- \(Y^{MH}_{i,t-1}\): previous MH symptom vector.
- \(\beta^{GI}_{0j}\), \(\beta^{MH}_{0k}\), \(\beta^B_0\): intercepts.
- \(\alpha^{GI}_j\), \(\alpha^{MH}_k\), \(\alpha^B\): compound-level coefficient vectors.
- \(\beta^{GI}_j\), \(\beta^{MH}_k\), \(\beta^B\): family-level coefficient vectors.
- \(\gamma_j\): GI autoregressive coefficients linking prior GI state to current GI risk.
- \(\lambda_k\): MH autoregressive coefficients linking prior MH state to current MH risk.
- \(\lambda^B\): coefficients linking prior MH state to current MH burden.
- \(\psi_j\): MH-to-GI cross-domain coupling coefficients.
- \(\rho_k\): GI-to-MH cross-domain coupling coefficients.
- \(\rho^B\): GI-to-MH burden coupling coefficients.
- \(\delta^{GI}_j\), \(\delta^{MH}_k\), \(\delta^B\): context-effect coefficients.
- \(\zeta^{GI}_j\), \(\zeta^{MH}_k\), \(\zeta^B\): pathway-effect coefficients.
- \(b^{GI}_{j,\mathrm{cohort}(i)}\), \(b^{MH}_{k,\mathrm{cohort}(i)}\), \(b^B_{\mathrm{cohort}(i)}\): cohort-specific offsets.

### Block-by-block meaning

Each latent score can be read schematically as

\[
\eta
=
\text{baseline}
+
\text{compound effects}
+
\text{family effects}
+
\text{pathway effects}
+
\text{same-domain history}
+
\text{cross-domain coupling}
+
\text{context effects}
+
\text{cohort offset}.
\]

That is the main interpretive advantage of the formulation: the score is not an opaque embedding, but an additive mechanism-aware decomposition of predicted symptom risk.

## Why the Model Is Joint Rather Than Separate

The mathematically distinctive feature is the bidirectional cross-domain coupling:

- \(\psi_j^{\top} Y^{MH}_{i,t-1}\) allows prior MH burden to affect GI risk,
- \(\rho_k^{\top} Y^{GI}_{i,t-1}\) allows prior GI burden to affect MH risk.

This matters because the repository is explicitly trying to model the gut-brain axis, not simply to solve two unrelated binary classification tasks. The coupling terms encode the claim that recent GI state changes can influence MH state transitions and vice versa.

The model therefore implements a coupled dynamical system rather than independent marginals:

\[
Y_{it} = f(F_{it}, X_{it}, Y_{i,t-1}) + \varepsilon_{it},
\]

with cross-domain recurrence inside \(f\).

## Temporal and History Features

The repository extends \(X_{it}\) beyond static covariates. The context vector includes engineered summaries of recent trajectory history, including:

- recent GI and MH means,
- short-window and long-window trends,
- inter-observation time gaps,
- historical family exposure averages,
- lagged GI burden deltas.

Thus \(X_{it}\) can be viewed as

\[
X_{it} = X^{\text{raw}}_{it} \oplus X^{\text{hist}}_{it},
\]

where \(X^{\text{hist}}_{it}\) is a deterministic functional of \(H_{i,t-1}\). This is important because it lets a largely linear-logistic model express nontrivial temporal memory without requiring a deep recurrent network.

## Treatment Assignment Model

The repository does not only model outcomes; it also models food assignment. For candidate food \(f\), a utility score is defined:

\[
U_{it}(f)
=
\theta^\top \phi(f, Y_{i,t-1}, X_{it}, H_{i,t-1}),
\]

where \(\phi\) includes food-family exposures, pathway activations, symptom burden, context interactions, and food-history similarity terms.

Observed food choice is then modeled via softmax:

\[
\Pr(F_{it}=f \mid Y_{i,t-1}, X_{it}, H_{i,t-1})

=
\frac{\exp(U_{it}(f))}
{\sum_{f' \in \mathcal{A}_{it}} \exp(U_{it}(f'))}.
\]

This component is methodologically important for two reasons:

1. it approximates the observational policy generating the dietary data,
2. it supports off-policy evaluation and causal-style reweighting.

## Initialization Strategy

The parameter initialization is not arbitrary. The repository builds initial food-family weights from biochemical priors and initializes symptom coefficients using centered exposure-outcome covariances. In simplified form, for family \(g\) and symptom \(j\),

\[
\beta_{jg}^{(0)}
\approx
\frac{1}{n}\sum_{r=1}^{n}
\left(G_{rg}-\bar{G}_g\right)\left(Y_{rj}-\bar{Y}_j\right).
\]

This gives the optimization a statistically informed starting point instead of random initialization. Recurrence and coupling parameters are then seeded with weak positive priors, especially along biologically plausible directions.

## Training Objective

The main objective is a regularized multi-task loss over transition pairs \((t-1, t)\).

### Symptom prediction loss

For binary or soft binary symptom labels, the repository uses logistic loss:

\[
\ell_{\text{log}}(y,\hat p)
=
-y\log(\hat p) - (1-y)\log(1-\hat p).
\]

For GI and MH tasks, the aggregate supervised loss is of the form

\[
\mathcal{L}_{\text{sup}}
=
\sum_{(i,t)}
\left[
\sum_j w^{GI}_{itj}\,\ell_{\text{log}}(Y^{GI}_{itj}, \hat p^{GI}_{itj})
+
\sum_k w^{MH}_{itk}\,\ell_{\text{log}}(Y^{MH}_{itk}, \hat p^{MH}_{itk})
+
w^B_{it}\,\ell_{\text{log}}(B^{MH}_{it}, \hat p^{B}_{it})
\right].
\]

The weights are not uniform. They absorb:

- class imbalance corrections,
- weaker trust in inferred proxy labels,
- coupling emphasis for transitions with informative GI change.

### Prior regularization

The repository shrinks parameters toward proposal-aligned priors:

\[
\mathcal{L}_{\text{prior}}
=
\lambda \sum_r (\theta_r - \theta^{\text{prior}}_r)^2.
\]

This is especially important in small or noisy cohorts, because it stabilizes learning around mechanistically plausible directions.

### Sparse cross-domain regularization

Cross-domain edges are additionally shrunk:

\[
\mathcal{L}_{\text{cross}}
=
\lambda_{\text{cross}} \|\theta_{\text{cross}}\|_1.
\]

This is a sensible choice because gut-brain coupling should be present, but not so unconstrained that every prior symptom dimension affects every downstream outcome without penalty.

### Coupling consistency objectives

The repository does something more specific than ordinary multi-task learning: it explicitly trains GI-to-MH coupling to explain symptom deltas.

If \(\hat p^{MH}_{itk}\) is the full MH prediction and \(\hat p^{MH,-GI}_{itk}\) is the ablated prediction with GI cross-domain terms removed, then the implied coupling contribution is

\[
\Delta^{\text{coup}}_{itk}
=
\hat p^{MH}_{itk} - \hat p^{MH,-GI}_{itk}.
\]

This is compared to an observed or proxy transition target such as

\[
\Delta^{MH}_{itk} = Y^{MH}_{itk} - Y^{MH}_{i,t-1,k}.
\]

The resulting penalty is approximately

\[
\mathcal{L}_{\text{coup}}
=
\lambda_{\text{coup}}
\sum_{(i,t),k}
\omega_{it}
\left(\Delta^{\text{coup}}_{itk} - \Delta^{MH}_{itk}\right)^2.
\]

An analogous direct burden-level coupling penalty is used for the MH burden head. This is one of the mathematically distinctive aspects of the repository: the model is not merely allowed to use cross-domain information; it is trained so that the cross-domain channel carries interpretable transition signal.

### Full objective

The training objective can therefore be summarized as

\[
\mathcal{L}
=
\mathcal{L}_{\text{sup}}
+
\mathcal{L}_{\text{coup}}
+
\mathcal{L}_{\text{prior}}
+
\mathcal{L}_{\text{cross}}.
\]

## Temporal Proxy Pretraining

For temporal AI4FoodDB, the repository includes a proxy-risk construction based on daily activity, hydration, sleep, stress, glucose variability, and meal regularity. Conceptually, this defines weak labels

\[
\tilde Y_{it} = g(X_{it}, C_{it}, Y_{i,t-1}),
\]

where \(g\) is a hand-crafted physiological heuristic.

This is not treated as final clinical truth. Instead, it supplies weak supervision for pretraining. In representation-learning terms, the repository uses temporal AI4FoodDB to estimate useful parameters in

\[
\theta_{\text{pre}} = \arg\min_\theta \mathcal{L}_{\text{proxy}}(\theta),
\]

then transfers those parameters into the observed-label fine-tuning stage.

## Transfer Learning Strategy

The default workflow is:

1. pretrain on temporal AI4FoodDB,
2. fine-tune on Flaredown,
3. evaluate external transportability on IBS multi-omics.

Mathematically, if \(\theta_0\) is the pretrained parameter state and \(\theta^\star\) is the fine-tuned model, then

\[
\theta^\star
=
\arg\min_\theta
\left[
\mathcal{L}_{\text{Flaredown}}(\theta)
+
\lambda \|\theta - \theta_0\|_2^2
\right].
\]

This makes the transfer stage an explicit regularized adaptation problem rather than a full restart from scratch.

That design is defensible: AI4FoodDB supplies temporal dietary structure, Flaredown supplies observed symptom supervision, and IBS supplies external stress-testing of transportability.

## Recommendation Layer

Given a candidate food set \(\mathcal{A}_{it}\), each food \(f\) is scored through predicted symptom burden. A simple abstract form is

\[
J_{it}(f)
=
\alpha \cdot \overline{p}^{GI}_{it}(f)
+
(1-\alpha)\cdot \overline{p}^{MH}_{it}(f),
\]

where \(\overline{p}^{GI}_{it}(f)\) and \(\overline{p}^{MH}_{it}(f)\) are aggregate predicted GI and MH risks under intervention \(do(F_{it}=f)\).

Recommendation amounts to

\[
f^\star_{it} = \arg\min_{f \in \mathcal{A}_{it}} J_{it}(f).
\]

The repository then decomposes the recommendation mechanistically by ablation. For family \(g\), the contribution to the predicted outcome is estimated as

\[
\mathrm{Contrib}_g(f)
=
J_{it}(f) - J_{it}(f \setminus g),
\]

where \(f \setminus g\) denotes the same food with family \(g\) removed from the structural pathway. This yields interpretable family-level explanations rather than opaque scores.

## Counterfactual and Causal Interpretation

The repository frames the model as a structural causal model with endogenous variables

\[
F_t,\; G_t,\; P_t,\; Y^{GI}_t,\; Y^{MH}_t,
\]

and exogenous disturbances \(\varepsilon\).

Given an observed transition, it supports an abduction-action-prediction style workflow:

1. abduction: infer exogenous noise consistent with the observed outcome,
2. action: intervene on the food variable \(F_t\),
3. prediction: propagate the intervention through the structural equations.

This produces intervention estimates of the form

\[
\mathbb{E}[Y_t \mid do(F_t=f), H_{t-1}].
\]

The repository also includes symbolic backdoor-style identification checks and Rosenbaum-type sensitivity analysis. In abstract terms, if \(\Gamma \ge 1\) bounds hidden-bias odds distortion, sensitivity analysis asks how large \(\Gamma\) must be before the intervention conclusion becomes unstable.

This is methodologically valuable because it acknowledges that observational food data may violate perfect ignorability.

## Evaluation Framework

The evaluation stack is notably broader than raw accuracy.

### Predictive discrimination

For GI and MH prediction, the repository computes metrics such as:

- area under the ROC curve,
- average precision,
- symptom-level macro-aggregation.

For AUC,

\[
\mathrm{AUC}
=
\Pr\!\left(\hat s(X^+) > \hat s(X^-)\right),
\]

estimated by pairwise ranking over positive and negative examples.

### Calibration

Calibration is assessed with Brier score and expected calibration error.

\[
\mathrm{Brier}
=
\frac{1}{n}\sum_{r=1}^{n}(\hat p_r - y_r)^2.
\]

Expected calibration error is estimated by binning probabilities and comparing mean confidence to empirical accuracy:

\[
\mathrm{ECE}
=
\sum_{b=1}^{B}
\frac{|I_b|}{n}
\left|
\mathrm{acc}(I_b)-\mathrm{conf}(I_b)
\right|.
\]

### Coupling fidelity

The repository measures whether predicted MH changes align with GI-driven dynamics using slope and Spearman correlation between predicted coupling effects and realized transitions. This is important because a model can have acceptable AUC while still failing the repository’s real scientific target: credible gut-brain interaction modeling.

### Robustness

Bootstrap confidence intervals, paired comparisons, ablations, and robustness scenarios are used to check whether observed gains are stable under:

- threshold changes,
- label perturbation,
- context dropout,
- symptom noise.

### Off-policy and recommendation evaluation

Because the observational policy is explicitly modeled, the repository also supports direct-method, inverse-propensity, self-normalized inverse-propensity, and doubly robust estimators. Abstractly:

\[
\hat V_{\mathrm{IPS}}
=
\frac{1}{n}\sum_{i=1}^{n}
\frac{\pi_e(a_i \mid x_i)}{\pi_b(a_i \mid x_i)} r_i,
\]

and

\[
\hat V_{\mathrm{DR}}
=
\frac{1}{n}\sum_{i=1}^{n}
\left[
\hat q(x_i,\pi_e)
+
\frac{\pi_e(a_i \mid x_i)}{\pi_b(a_i \mid x_i)}
\left(r_i-\hat q(x_i,a_i)\right)
\right].
\]

This elevates the repository from pure prediction to policy evaluation.

## Methodological Interpretation of What the Repository Is Doing

In professional terms, the repository is implementing a four-layer scientific workflow.

### Layer 1: biochemical grounding

Foods are converted into quantitative compound exposures and then compressed into interpretable compound-family and pathway representations.

### Layer 2: temporal clinical modeling

Those representations are inserted into a coupled sequential risk model that predicts both GI and MH symptom trajectories while accounting for history and context.

### Layer 3: transfer learning across supervision quality

The repository leverages weaker but temporally rich data for pretraining, then uses more clinically direct symptom data for fine-tuning.

### Layer 4: intervention-oriented recommendation

The trained model is used not only to forecast risk, but to estimate the effect of substituting one food exposure for another and to attribute that estimated effect to mechanistic families and pathways.

## Strengths of the Current Methodology

The repository’s methodology is strong in several ways.

First, it avoids the common mistake of collapsing food into unstructured identifiers. The compound-family-pathway hierarchy introduces biologically meaningful inductive bias.

Second, it handles the gut-brain problem as a coupled dynamical system rather than as two disconnected classifiers.

Third, it distinguishes clearly between observed-label cohorts and proxy-label cohorts, using each for the statistical role it is best suited to perform.

Fourth, it incorporates explicit causal-style machinery for intervention estimation and sensitivity analysis rather than presenting recommendations as purely correlational rankings.

## Important Methodological Caveats

The repository is also appropriately constrained.

- Some labels, especially in temporal AI4FoodDB and IBS multi-omics, are proxy-derived rather than direct clinical outcomes.
- Cohort pooling is harmonization, not record linkage.
- The causal interpretation depends on sequential ignorability and on the adequacy of observed context variables.
- The mechanistic graph is a structured prior, not proof of biochemical causation.

These caveats do not weaken the repository conceptually; they clarify that the current implementation is best interpreted as a mechanism-guided observational modeling and transfer-learning platform.

## Conclusion

This repository is implementing a mathematically structured dietary decision system centered on joint GI and MH risk. Its essential methodological contribution is the combination of:

\[
\text{mechanistic food representation}
\;+\;
\text{temporal joint symptom modeling}
\;+\;
\text{transfer learning across cohorts}
\;+\;
\text{counterfactual recommendation}.
\]

The data assets are used in complementary roles:

- FooDB and FoodAtlas construct the biochemical prior,
- NHANES provides pooled population supervision,
- temporal AI4FoodDB provides proxy-task pretraining,
- Flaredown provides observed trigger-to-symptom fine-tuning,
- IBS multi-omics provides external transfer evaluation.

Taken together, the repository is best understood as a professional prototype of a mechanism-aware, intervention-oriented gut-brain dietary modeling framework, with the mathematics built around structured exposure aggregation, coupled logistic state transitions, regularized transfer learning, and causal-style counterfactual evaluation.
