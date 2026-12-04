"""Nutrition/FODMAP-augmented synthetic food-response simulator (v5).

This is a designed simulation benchmark, not a clinical outcome model. Food
composition is supplied by a frozen, cited menu catalog; patient response and
longitudinal outcomes are generated here.
"""
from __future__ import annotations

import numpy as np

OBSERVATION_NOISE_SD = 0.20
ORACLE_QUADRATURE_ORDER = 8


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def logit(x):
    p = np.clip(np.asarray(x, dtype=float), 0.01, 0.99)
    return np.log(p) - np.log1p(-p)


class Simulator:
    """Seeded two-outcome transition simulator using per-serving food features."""

    def __init__(self, seed: int, catalog: dict, alignment: float = 0.0):
        self.seed = int(seed)
        self.features = np.asarray(catalog["standardized_features"], dtype=float)
        self.foods = catalog["foods"]
        self.feature_names = list(catalog["feature_names"])
        self.food_count, self.feature_count = self.features.shape
        rng = np.random.default_rng(seed)
        self.frequency = rng.normal(0, 0.65, (2, 32, self.feature_count + 5))
        self.phase = rng.uniform(-np.pi, np.pi, (2, 32))
        self.output = rng.normal(0, 0.62, (2, 32))
        self.population_food = rng.normal(0, 0.22, (2, self.feature_count))
        self.memory_projection = rng.normal(0, 0.20, (2, self.feature_count))
        self.noise = OBSERVATION_NOISE_SD
        # Retained as a parameter for a common interface; this benchmark uses 0.
        self.alignment = float(alignment)

    def new_patient(self, baseline_state, phenotype, feature_names, scenario_slope, rng):
        ix = {name: i for i, name in enumerate(feature_names)}
        gi_trait = sum(float(phenotype[ix[n]]) - 0.5 for n in ("gi_abdominal_pain", "gi_bloating"))
        mh_trait = sum(float(phenotype[ix[n]]) - 0.5 for n in ("mh_depressed_mood", "mh_stress_level"))

        # Phenotype-linked means align weakly with each cohort's population
        # food-response vector. Residual heterogeneity is broad and signed.
        direction = self.population_food / np.maximum(np.linalg.norm(self.population_food, axis=1, keepdims=True), 1e-6)
        traits = np.asarray([gi_trait, mh_trait])
        slopes = scenario_slope * traits[:, None] * 0.40 * direction
        food_sensitivity = slopes + rng.normal(0, 0.32, (2, self.feature_count))

        # GI FODMAP response is separately nonnegative and varies by patient.
        fodmap_start = next((i for i, n in enumerate(self.feature_names) if n == "excess_fructose_g"), self.feature_count)
        fodmap_end = self.feature_count
        if fodmap_start < fodmap_end:
            latent = rng.normal(-1.0 + 0.45 * scenario_slope * gi_trait, 0.55, fodmap_end - fodmap_start)
            food_sensitivity[0, fodmap_start:fodmap_end] = np.logaddexp(0, latent)

        baseline = 0.25 * logit(baseline_state) + rng.normal(0, 0.15, 2)
        coupling = float(np.clip(
            rng.normal(0.25 * scenario_slope * (gi_trait + mh_trait), 0.90), -1.5, 1.5
        ))
        return {"baseline": baseline, "food_sensitivity": food_sensitivity, "coupling": coupling}

    def logits(self, food, previous, context, memory, patient):
        xfood = self.features[int(food)]
        feature = np.r_[xfood, np.asarray(previous), float(context), np.asarray(memory)]
        nonlinear = np.sin(np.einsum("hkd,d->hk", self.frequency, feature) + self.phase)
        nonlinear = (nonlinear * self.output).sum(axis=1) * np.sqrt(2.0 / self.output.shape[1])
        food_term = self.population_food @ xfood + patient["food_sensitivity"] @ xfood
        response = np.tanh(nonlinear + food_term)
        base = patient["baseline"] + 0.55 * logit(previous)
        base += 0.30 * np.tanh(memory) + 0.25 * float(context) * np.array([1.0, -1.0])
        return np.clip(base + response, -6, 6)

    def mean(self, food, previous, context, memory, patient, order=None):
        return self.mean_all(previous, context, memory, patient, order)[int(food)]

    def mean_all(self, previous, context, memory, patient, order=None):
        """Vectorized expected next outcomes for every catalog candidate."""
        q = int(order or ORACLE_QUADRATURE_ORDER)
        nodes, weights = np.polynomial.hermite.hermgauss(q)
        noise = nodes * np.sqrt(2.0) * self.noise
        weights = weights / np.sqrt(np.pi)
        xfood = self.features
        feature = np.c_[xfood,
                        np.broadcast_to(np.asarray(previous), (self.food_count, 2)),
                        np.full(self.food_count, float(context)),
                        np.broadcast_to(np.asarray(memory), (self.food_count, 2))]
        nonlinear = np.sin(np.einsum("fd,hkd->hfk", feature, self.frequency) + self.phase[:, None, :])
        nonlinear = (nonlinear * self.output[:, None, :]).sum(axis=2) * np.sqrt(2.0 / self.output.shape[1])
        food_term = xfood @ self.population_food.T + xfood @ patient["food_sensitivity"].T
        base = patient["baseline"] + 0.55 * logit(previous)
        base += 0.30 * np.tanh(memory) + 0.25 * float(context) * np.array([1.0, -1.0])
        logits = np.clip(base[None, :] + np.tanh(nonlinear.T + food_term), -6, 6)
        gi = sigmoid(logits[:, 0, None] + noise[None, :])
        mh = sigmoid(
            logits[:, 1, None, None]
            + patient["coupling"] * np.tanh(2 * (gi[:, :, None] - 0.5))
            + noise[None, None, :]
        )
        gi_mean = gi @ weights
        mh_mean = np.einsum("i,fij,j->f", weights, mh, weights, optimize=True)
        return np.c_[gi_mean, mh_mean]

    def observed(self, food, previous, context, memory, patient, rng):
        logits = self.logits(food, previous, context, memory, patient)
        gi = sigmoid(logits[0] + rng.normal(0, self.noise))
        mh = sigmoid(
            logits[1] + patient["coupling"] * np.tanh(2 * (gi - 0.5))
            + rng.normal(0, self.noise)
        )
        return np.asarray([gi, mh])

    def update_memory(self, memory, previous, food):
        xfood = self.features[int(food)]
        return (0.65 * np.asarray(memory) + 0.35 * (np.asarray(previous) - 0.5)
                + 0.15 * np.tanh(self.memory_projection @ xfood))
