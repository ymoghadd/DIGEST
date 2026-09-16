from dataclasses import asdict, dataclass
import json
from math import exp
from pathlib import Path
from random import Random

from ..evaluation import train_test_split_by_patient
from ..schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState
from .config import SimulatorConfig
from .foods import food_graph, food_library
from .oracle import PatientOracle, TransitionOracle, structural_outcome, oracle_recommendation_label


def behavior_policy(gi, mh, previous_food, context, patient, exploration):
    foods = food_library()
    logits = [patient.preference[i] + 0.6 * (food.food_id == previous_food)
              - 1.2 * gi * food.compounds["synthetic_c1"]
              - 0.9 * mh * food.compounds["synthetic_c2"]
              + 0.4 * context * (food.compounds["synthetic_c1"] - food.compounds["synthetic_c2"])
              for i, food in enumerate(foods)]
    weights = [exp(x - max(logits)) for x in logits]
    return {food.food_id: exploration / len(foods) + (1 - exploration) * w / sum(weights)
            for food, w in zip(foods, weights, strict=True)}


@dataclass(slots=True)
class SyntheticDataset:
    observed: list[PatientTrajectory]
    config: SimulatorConfig
    patients: dict[str, PatientOracle]
    transitions: dict[str, list[TransitionOracle]]

    def splits(self):
        assert_observed(self.observed)
        return train_test_split_by_patient(self.observed, seed=self.config.seed, stratify_outcomes=False)

    def save(self, directory):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        assert_observed(self.observed)
        files = {
            "observed.json": [asdict(t) for t in self.observed],
            "simulator_config.json": asdict(self.config),
            "food_mapping.json": {"foods": [asdict(f) for f in food_library()], "graph": asdict(food_graph())},
            "oracle.json": {"patients": {k: asdict(v) for k, v in self.patients.items()},
                            "transitions": {k: [asdict(v) for v in values] for k, values in self.transitions.items()},
                            "recommendations": {k: [oracle_recommendation_label(self.config, self.patients[k], record,
                                                       food_library()) for record in values]
                                                 for k, values in self.transitions.items()},
                            "configuration": asdict(self.config)},
            "split_manifest.json": {name: [t.patient_id for t in group]
                                    for name, group in zip(("train", "validation", "test"), self.splits(), strict=True)},
        }
        for name, payload in files.items():
            (root / name).write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def assert_observed(trajectories):
    """Allowlist model-facing dictionaries, including otherwise extensible metadata."""
    foods = {f.food_id: f for f in food_library()}
    ids = set()
    for trajectory in trajectories:
        assert type(trajectory) is PatientTrajectory
        assert trajectory.patient_id.startswith("synthetic::") and trajectory.patient_id not in ids
        ids.add(trajectory.patient_id)
        for i, obs in enumerate(trajectory.observations):
            assert type(obs) is PatientObservation and obs.time_index == i
            assert type(obs.context) is ContextFeatures and set(obs.context.values) == {"synthetic_context"}
            assert -1 <= obs.context.values["synthetic_context"] <= 1
            assert type(obs.food) is FoodItem and obs.food == foods[obs.food.food_id]
            assert type(obs.symptoms) is SymptomState
            assert set(obs.symptoms.gi) == {"abdominal_pain"} and set(obs.symptoms.mh) == {"fatigue"}
            assert all(0 <= v <= 1 for v in (*obs.symptoms.gi.values(), *obs.symptoms.mh.values()))


def load_observed(path):
    """Read only observed.json; reject extra fields rather than discarding them."""
    trajectories = []
    for row in json.loads(Path(path).read_text()):
        assert set(row) == {"patient_id", "observations"}
        observations = []
        for obs in row["observations"]:
            assert set(obs) == {"time_index", "food", "symptoms", "context"}
            observations.append(PatientObservation(obs["time_index"], FoodItem(**obs["food"]),
                                SymptomState(**obs["symptoms"]), ContextFeatures(**obs["context"])))
        trajectories.append(PatientTrajectory(row["patient_id"], observations))
    assert_observed(trajectories)
    return trajectories


def generate_dataset(config=SimulatorConfig()):
    rng = Random(config.seed)
    foods = food_library()
    trajectories, patients, transitions = [], {}, {}
    for index in range(config.patients):
        pid = f"synthetic::{index:05d}"
        patient = PatientOracle(**{name: rng.uniform(*getattr(config, name)) for name in
                                ("baseline_gi", "baseline_mh", "gi_persistence", "mh_persistence",
                                 "food_sensitivity", "noise_scale", "context_sensitivity")},
                                preference=tuple(rng.uniform(*config.preference) for _ in foods))
        patients[pid] = patient
        # Initial state and incoming food are a boundary condition, not a supervised transition.
        obs = [PatientObservation(0, foods[0], SymptomState({"abdominal_pain": rng.uniform(0.1, 0.6)},
                                                         {"fatigue": rng.uniform(0.1, 0.6)}),
                                  ContextFeatures({"synthetic_context": rng.uniform(-1, 1)}))]
        records = []
        for step in range(1, config.observations):
            previous = obs[-1]
            gi, mh = previous.symptoms.gi["abdominal_pain"], previous.symptoms.mh["fatigue"]
            context = previous.context.values["synthetic_context"]
            probabilities = behavior_policy(gi, mh, previous.food.food_id, context, patient, config.exploration)
            food = rng.choices(foods, weights=list(probabilities.values()), k=1)[0]
            record = TransitionOracle(pid, step, gi, mh, context,
                                      rng.gauss(0, patient.noise_scale), rng.gauss(0, patient.noise_scale),
                                      food.food_id, probabilities, probabilities[food.food_id])
            symptoms = structural_outcome(config, patient, record, food)
            obs.append(PatientObservation(step, food, symptoms,
                       ContextFeatures({"synthetic_context": rng.uniform(-1, 1)})))
            records.append(record)
        trajectories.append(PatientTrajectory(pid, obs))
        transitions[pid] = records
    assert_observed(trajectories)
    return SyntheticDataset(trajectories, config, patients, transitions)
