# DIGEST v5 comparison runs

This guide builds the environment, creates the 1,000-patient synthetic datasets,
trains and validates DIGEST and four comparison models, freezes their test
predictions, and evaluates them to produce tables and figures. The benchmark is
synthetic; its metrics are not clinical evidence.

## 1. Build the environment

Use Python 3.11 or newer. DoFlow requires CUDA, so use a machine with a
CUDA-capable GPU and a CUDA-enabled PyTorch installation.

```bash
cd /home/ubuntu/DIGEST
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[comparisons]'
```

Confirm that PyTorch can see the GPU before running the comparison:

```bash
python -c 'import torch; print(torch.cuda.is_available())'
```

The command should print `True`. If it prints `False`, install the CUDA-enabled
PyTorch build appropriate for the machine, then install the project comparison
extra again. On DoFlow's first run, the pinned upstream RNN/CNF source is
downloaded to `~/.cache/digest/doflow/` and checked against its expected SHA-256.

## 2. Generate the datasets

The generators use the catalog and source-patient templates bundled under
`scripts/data/`; they do not need external data downloads. Each output directory
must be empty. Skip a generation command if its dataset already exists, or use a
new `--output` path.

Generate the seed-303 dataset (15 seeds × 3 scenarios = 45 cohorts, 1,000
patients per cohort):

```bash
python scripts/generate_nutrition_fodmap_v5_1000_seed303.py \
  --output comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients \
  --seed-start 303101 --seed-end 303115 --patients 1000
```

Generate the seed-605 dataset (45 seeds × 3 scenarios = 135 cohorts, 1,000
patients per cohort):

```bash
python scripts/generate_nutrition_fodmap_v5_1000_seed605.py \
  --output comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients_seed605 \
  --seed-start 605101 --seed-end 605145 --patients 1000
```

Each cohort has 30 observed states and 29 transitions. Patient splits are
700 train, 150 validation, and 150 test. Logged foods and their outcomes are
the factual training data; the oracle contains expected outcomes for all
candidate foods and is used only for evaluation after predictions are frozen.

## 3. Train, validate, and evaluate all five models

Run the comparison script once per dataset. Each run fits DIGEST, DoFlow,
G-Net, G-Transformer, and Causal Transformer on training patients; selects
hyperparameters using factual validation MSE; saves frozen predictions; and
then evaluates the predictions against the test oracle. Training, validation,
and test split metrics are saved. Train and validation oracle scores are
descriptive and are not used to choose models.

If a run is interrupted, rerun the same command with the same dataset and
output path. The runner resumes only cohorts whose saved prediction files
match their recorded hashes, and recomputes incomplete or mismatched cohorts.
Aggregate result files are written after the run finishes all requested
cohorts.

Seed 303:

```bash
python scripts/run_nutrition_fodmap_v5_1000_seed303_split_metrics.py \
  --data comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients \
  --output comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients_seed303_comparison \
  --seeds $(seq 303101 303115)
```

Seed 605:

```bash
python scripts/run_nutrition_fodmap_v5_1000_seed303_split_metrics.py \
  --data comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients_seed605 \
  --output comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients_seed605_comparison \
  --seeds $(seq 605101 605145)
```

The full comparison implementation is in tracked source files under
`src/digest/synthetic/`: `v5_comparison.py` runs the experiment;
`digest_nutrition_fodmap_v5.py` implements the 147-feature DIGEST population
model and factual-prefix online-ridge patient correction; `v5_doflow.py`
implements the DoFlow benchmark adapter; and `g_net.py`, `g_transformer.py`,
and `causal_transformer.py` implement the other comparison models. The scripts
under `scripts/` are command-line entry points and dataset generators. No
training or evaluation implementation is loaded from the Git-ignored
`comparisons/` directory.

For compatibility with archived comparison files, the runner retains the
serialized method key `selected2d` for DIGEST online-ridge predictions and
legacy `pruned_digest` names in protocol metadata. These are output-schema names;
the implemented model is the 147-feature DIGEST architecture described above.

## Paper-associated DIGEST architecture (195 features)

The paper's reported 39.5% Top-1 oracle agreement result (mean top-1 regret
0.02132) is associated with the 195-feature DIGEST model, not the 147-feature
model run by the commands above. Its implementation is
[`src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py`](src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py).
That module contains the 11 shared features and 184-feature nonlinear food
basis, plus the 16-descriptor factual-prefix online-ridge patient correction.
The matching archived protocol and results are under
`comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients/all_models/`
(including `protocol.json` and `README.md`).

The current comparison commands above use the later 147-feature model in
`digest_nutrition_fodmap_v5.py`. To run the same train, validation, frozen
prediction, and evaluation pipeline with the paper-associated 195-feature
DIGEST implementation and all four comparison models, pass
`--digest-variant paper_195`. For the seed-303 data:

```bash
python scripts/run_nutrition_fodmap_v5_1000_seed303_split_metrics.py \
  --digest-variant paper_195 \
  --data comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients \
  --output comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients_seed303_paper_195 \
  --seeds $(seq 303101 303115)
```

For the seed-605 data, use:

```bash
python scripts/run_nutrition_fodmap_v5_1000_seed303_split_metrics.py \
  --digest-variant paper_195 \
  --data comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients_seed605 \
  --output comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients_seed605_paper_195 \
  --seeds $(seq 605101 605145)
```

The chosen architecture is recorded in each output's `protocol.json`; the
default output path for `paper_195` is also separate from the 147-feature
default. The saved paper result remains the archived result referenced above;
a new run is a reproduction attempt and should be reported with its newly
computed metrics, not assumed to match the archived 39.5% result.

For a focused reproduction of DIGEST's Top-1 agreement and regret without
retraining the comparison baselines, run:

```bash
python scripts/replicate_paper_digest_v5_195.py \
  --data comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients \
  --output comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients_seed303_paper_195_digest_only \
  --seeds $(seq 303101 303115)
```

This fits the 195-feature DIGEST model on each cohort's factual training
transitions, selects both ridge penalties using factual validation MSE, and
scores only after predictions are made on test patients. It writes per-cohort
metrics, the aggregate summary, and a protocol manifest.

## 4. Find the results

Each output directory contains `summary_metrics.csv` (overall Top-1 agreement,
regret, and other metrics with confidence intervals), `cohort_metrics.csv`,
`split_metrics_by_cohort.csv`, `report.json`, `protocol.json`,
`frozen_selection.json`, and frozen prediction files. It also contains
comparison plots, including Top-1/regret intervals, paired differences,
scenario results, and the oracle-margin analysis.

The commands above write to:

- `comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients_seed303_comparison/`
- `comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients_seed605_comparison/`

Datasets and results are excluded by `.gitignore`; model and runner source code
is kept in `src/` and `scripts/` so it remains available to version control.
