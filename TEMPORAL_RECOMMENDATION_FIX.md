# Patient-specific recommendations in the temporal ablation

The temporal ablation previously called the recommendation evaluator with its
population-only defaults. Its learned food effects were shared across patients,
while the synthetic generator includes responses with opposite signs. Temporal
features could improve symptom prediction without changing the selected food.

`scripts/run_component_ablation.py` now defaults to
`--recommendation-policy coefficients` for synthetic recommendations. It fits the
existing residual food-coefficient prior on that split's training patients, then
updates independent GI/MH food effects from each validation patient's observed
prefix. The next outcome and simulator oracle are never used to select food.
The adapted symptom heads also supply the recommendation burden, keeping those
predictions and the decision objective aligned. No randomization or food-ID rule
is used to force recommendation diversity.

Each result retains `population_recommendation` as a control and saves
`recommendation_prior`. `recommendation` contains the adapted policy. Use
`--recommendation-policy population` (or `RECOMMENDATION_POLICY=population` with
`scripts/run_temporal_ablation.sh`) to reproduce the old decision policy.

The original `patients`, `metrics`, and paired MSE summary still evaluate the
population model. Patient coefficient adaptation is a separate decision layer;
those MSE ablations are not an ablation of the full adapted policy. Adaptation
continues to use observed prefixes even when base-model history is disabled.
When all candidate-food feature blocks are disabled, the adapter fits only a
baseline correction, preserving the food-blind control.

Recommendation summaries now include choice counts, the fraction with tied best
scores, and the regret of each constant-food policy. The history-only variant
ties all candidates; its selected food follows input order and is not evidence
of learned food preference. Constant-food regrets are retrospective oracle
diagnostics, never a policy-selection input.

Validation uses the original three patient splits with 100 patients, 50
observations, and 12 training epochs. Twenty reserved test patients remain
unevaluated. See `artifacts/temporal-ablation-ranking-fix/summary.md` for the
reproduced population and adapted results. This fixes the synthetic ablation's
recommendation path; other callers retain their explicit adaptation settings.

## Hierarchical residual corrections

`--recommendation-policy hierarchical_residual` retains the population model's
temporal predictions and adds patient-specific corrections to its symptom
logits. The correction includes food doses, previous symptoms, context and
food-by-symptom interactions. A joint empirical-Bayes prior learned on training
patients shares evidence across coefficient groups and heads. Validation updates
use only the observed prefix. The default remains `coefficients` so this is an
explicit policy comparison rather than a silent change to an existing ablation.

Run the reference comparison with:

```bash
python scripts/run_component_ablation.py \
  --output artifacts/my-hierarchical-residual-run --dataset synthetic \
  --scenario combined --patients 100 --observations 50 --epochs 12 \
  --seeds 0 1 2 --variants reference \
  --recommendation-policy hierarchical_residual
```

## Exact matching and future noise (historical v1)

The existing oracle ranks foods using the same realized future GI/MH noise for
each candidate. That noise is unavailable when making a recommendation. Even
knowing the true patient parameters cannot in general determine which food will
win after those random disturbances are realized.

The diagnostic in `artifacts/temporal-ablation-hierarchical-residual/` estimates
the best possible expected matching rate when the true patient parameters are
known but future noise is hidden. For each validation state it resamples 8,192
noise pairs and takes the largest probability of a food being optimal. Averaged
over the original three splits, the estimate is about 70.8% (72.5%, 72.5%, 67.5%
by split). This is a Monte Carlo estimate of a privileged expected-accuracy
ceiling, not a deterministic bound on every finite sample or a learned-policy
result. Oracle parameters are excluded from all learned-policy predictions.

Exact matching of realized noisy winners should therefore be accompanied by
regret. A separately defined expected-outcome oracle could answer a different
question, but must not replace this benchmark's labels to inflate accuracy.

New runs now use the explicitly versioned expected-outcome oracle described in
`SYNTHETIC_BENCHMARK.md`. The ceiling above applies only to the historical
realized-noise target, retained as a separate diagnostic.
