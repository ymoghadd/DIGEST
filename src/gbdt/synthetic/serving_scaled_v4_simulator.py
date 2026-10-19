"""Canonical serving-scaled v4 synthetic transition simulator.

This simulator defines the food-response benchmark used by the Selected 2D
confirmatory experiment. It contains no model-fitting or scoring code.
"""
from __future__ import annotations

import numpy as np

from .serving_scaled_alignment import transition_action

ORACLE_QUADRATURE_ORDER = 16
OBSERVATION_NOISE_SD = 0.20


def sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -35, 35)))


def simulator_state_logit(value):
    p = np.clip(np.asarray(value), 0.01, 0.99)
    return np.log(p) - np.log1p(-p)


def advance_simulator_memory(memory, previous, food, doses, dose_projection):
    """Shared NumPy form of the generator's lag update."""
    return (0.65 * np.asarray(memory) + 0.35 * (np.asarray(previous) - 0.5)
            + 0.15 * np.tanh(np.asarray(doses)[int(food)] @ np.asarray(dose_projection).T))


class Simulator:
    """Random Fourier transition mechanism used by serving-scaled v4."""

    def __init__(self, seed, catalog, alignment=0.0):
        rng = np.random.default_rng(seed)
        self.doses = np.asarray([food["normalized_doses"] for food in catalog["foods"]])
        self.fodmap_vectors = np.asarray(
            [food["fodmap_annotation"]["family_vector"] for food in catalog["foods"]],
            dtype=float,
        )
        self.family_names = list(catalog["fodmap_family_names"])
        evidence = np.asarray(catalog["evidence_features"])
        direction = evidence[:, 1] + evidence[:, 3] - evidence[:, 0] - evidence[:, 2]
        self.evidence_signal = (direction - direction.mean()) / max(direction.std(), 0.01)
        self.alignment = alignment
        # Fixed random nonlinear response surface, independent of model fits.
        self.frequency = rng.normal(0, 1.3, (2, 24, 9))
        self.phase = rng.uniform(-np.pi, np.pi, (2, 24))
        self.output = rng.normal(0, 0.30, (2, 24))
        self.dose_projection = rng.normal(0, 0.5, (2, 4))
        self.noise = OBSERVATION_NOISE_SD

    def logits(self, food, previous, context, memory, patient):
        feature = np.r_[self.doses[food], previous, context, memory]
        nonlinear = (
            np.sin(np.einsum("hkd,d->hk", self.frequency, feature) + self.phase)
            * self.output
        ).sum(axis=1)
        dose = self.doses[food] @ self.dose_projection.T
        response = np.tanh(nonlinear + patient["sensitivity"] * dose)
        base = patient["baseline"] + 0.55 * simulator_state_logit(previous)
        base += 0.30 * np.tanh(memory) + 0.25 * context * np.array([1.0, -1.0])
        base += (1 - abs(self.alignment) * 0.5) * response
        base += self.alignment * 0.6 * self.evidence_signal[food] * np.array([0.6, 1.0])
        base[0] += patient["fodmap_sensitivity"] * float(
            self.fodmap_vectors[food] @ patient["fodmap_profile"]
        )
        return np.clip(base, -5, 5)

    def mean(self, food, previous, context, memory, patient, order=None):
        """Noisy-transition expectation used as the oracle outcome."""
        q = order or ORACLE_QUADRATURE_ORDER
        nodes, weights = np.polynomial.hermite.hermgauss(q)
        normal = nodes * np.sqrt(2) * self.noise
        weights = weights / np.sqrt(np.pi)
        logits = self.logits(food, previous, context, memory, patient)
        gi = sigmoid(logits[0] + normal)
        mh = sigmoid(
            logits[1]
            + patient["coupling"] * np.tanh(2 * (gi[:, None] - 0.5))
            + normal[None, :]
        )
        return np.array([gi @ weights, weights @ mh @ weights])

    def observed(self, food, previous, context, memory, patient, rng):
        logits = self.logits(food, previous, context, memory, patient)
        gi = sigmoid(logits[0] + rng.normal(0, self.noise))
        mh = sigmoid(
            logits[1]
            + patient["coupling"] * np.tanh(2 * (gi - 0.5))
            + rng.normal(0, self.noise)
        )
        return np.array([gi, mh])

    def update_memory(self, memory, previous, food):
        """Advance memory after state t and the action causing state t+1."""
        return advance_simulator_memory(
            memory, previous, food, self.doses, self.dose_projection
        )

    def factual_transitions(self, raw, contexts, actions, patient_index, patient=None):
        """Return aligned factual rows; the recorded action causes outcome t+1."""
        rows = []
        memory = np.zeros(2)
        for t in range(raw.shape[1] - 1):
            previous = np.asarray(raw[patient_index, t, -2:])
            food = transition_action(actions, patient_index, t)
            context = float(contexts[patient_index, t, 0])
            target = np.asarray(raw[patient_index, t + 1, -2:])
            rows.append({
                "transition": t,
                "food": food,
                "previous": previous.copy(),
                "context": context,
                "memory": memory.copy(),
                "target": target.copy(),
                "noiseless_logits": (
                    self.logits(food, previous, context, memory, patient)
                    if patient is not None else None
                ),
            })
            memory = self.update_memory(memory, previous, food)
        return rows
