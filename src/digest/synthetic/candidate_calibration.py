"""Small global additive candidate/state calibration after residual adaptation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .residual_calibration import train_examples
from .residual_calibration import FOOD_IDS

@dataclass
class CandidateResidualScales:
    scales: np.ndarray
    regularization: float
    version: str = "candidate_residual_scales_v1"
    def scale(self, food_id):
        return float(self.scales[list(FOOD_IDS).index(food_id)])
    def to_dict(self):
        return {"version": self.version, "food_ids": list(FOOD_IDS), "scales": self.scales.tolist(), "regularization": float(self.regularization), "bounds": [0.0, 2.0]}

def fit_candidate_residual_scales(examples, regularization=0.01, steps=100, learning_rate=0.03, alpha_max=2.0):
    if not examples:
        raise ValueError("Candidate residual scaling requires training examples")
    scales = np.ones(len(FOOD_IDS), dtype=float)
    food_index = {food_id: i for i, food_id in enumerate(FOOD_IDS)}
    for _ in range(steps):
        gradient = np.zeros_like(scales)
        for example in examples:
            pairs = example["pairs"]
            pair_grad = np.zeros_like(scales)
            for pair in pairs:
                alt = FOOD_IDS[int(np.argmax(np.asarray(pair["alternative_features"])[-len(FOOD_IDS):]))]
                pref = FOOD_IDS[int(np.argmax(np.asarray(pair["preferred_features"])[-len(FOOD_IDS):]))]
                margin = pair["population_margin"] + scales[food_index[alt]] * pair["alternative_residual"] - scales[food_index[pref]] * pair["preferred_residual"]
                derivative = float(np.clip(margin - pair["oracle_margin"], -1.0, 1.0))
                pair_grad[food_index[alt]] += derivative * pair["alternative_residual"]
                pair_grad[food_index[pref]] -= derivative * pair["preferred_residual"]
            gradient += pair_grad / max(len(pairs), 1)
        gradient /= max(len(examples), 1)
        gradient += 2.0 * regularization * (scales - 1.0)
        scales = np.clip(scales - learning_rate * gradient, 0.0, alpha_max)
    return CandidateResidualScales(scales, regularization)

def fit_scales_from_training(dataset, train, model, prior, regularization=0.01):
    return fit_candidate_residual_scales(train_examples(dataset, train, model, prior), regularization=regularization)



@dataclass
class GlobalCandidateCalibrator:
    weights: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    regularization: float
    version: str = "global_candidate_calibration_v1"

    def correction(self, features):
        x = (np.asarray(features, dtype=float) - self.mean) / self.scale
        return float(x @ self.weights)

    def to_dict(self):
        return {"version": self.version, "weights": self.weights.tolist(),
                "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "regularization": float(self.regularization)}


def fit_calibrator(examples, regularization=0.1, steps=20, learning_rate=0.03):
    if not examples:
        raise ValueError("Candidate calibration requires training examples")
    raw = np.asarray([features for ex in examples for pair in ex["pairs"]
                      for features in (pair["alternative_features"], pair["preferred_features"])])
    mean = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x = (raw - mean) / scale
    weights = np.zeros(x.shape[1], dtype=float)
    offset = 0
    for ex in examples:
        for pair in ex["pairs"]:
            pair["alternative_x"] = x[offset]
            pair["preferred_x"] = x[offset + 1]
            offset += 2
    for _ in range(steps):
        gradient = np.zeros_like(weights)
        count = 0
        for ex in examples:
            margins = []
            for pair in ex["pairs"]:
                margin = pair["population_margin"] + pair["alternative_x"] @ weights - pair["preferred_x"] @ weights
                margins.append(margin)
            hardest = int(np.argmin(margins))
            selected = list(range(len(ex["pairs"]))) + [hardest]
            for j in selected:
                pair = ex["pairs"][j]
                error = (pair["population_margin"] + pair["alternative_x"] @ weights
                         - pair["preferred_x"] @ weights - pair["oracle_margin"])
                derivative = error if abs(error) <= 1.0 else (1.0 if error > 0 else -1.0)
                direction = pair["alternative_x"] - pair["preferred_x"]
                gradient += derivative * direction / len(selected)
                count += 1
        gradient /= max(count, 1)
        gradient += 2 * regularization * weights
        weights -= learning_rate * gradient
    return GlobalCandidateCalibrator(weights, mean, scale, regularization)


def fit_from_training(dataset, train, model, prior, regularization=0.1):
    return fit_calibrator(train_examples(dataset, train, model, prior), regularization=regularization)

