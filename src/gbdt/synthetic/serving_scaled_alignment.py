"""Shared indexing and logged-policy calculations for serving-scaled v4."""
import numpy as np


def transition_action(actions, patient, transition):
    """Action drawn at state t and used to produce the outcome at t+1."""
    return int(actions[int(patient), int(transition) + 1])


def transition_actions(actions, patient_ids):
    """Actions causing the transitions from each observed state in a cohort."""
    ids = np.asarray(patient_ids, dtype=int)
    return np.asarray(actions)[ids, 1:]


def observation_action(actions, patient, observation):
    """Food recorded at an observed time; time zero is the initial sentinel."""
    observation = int(observation)
    return 0 if observation == 0 else transition_action(actions, patient, observation-1)


def factual_predictions(prediction, actions, patient_ids):
    """Pick each patient's logged action at each state-to-next-state step."""
    ids = np.asarray(patient_ids, dtype=int)
    steps = np.arange(prediction.shape[1])
    return prediction[np.arange(len(ids))[:, None], steps[None, :],
                      actions[ids, 1:prediction.shape[1] + 1]]


def factual_mse(prediction, raw, actions, patient_ids):
    ids = np.asarray(patient_ids, dtype=int)
    observed = factual_predictions(prediction, actions, ids)
    target = raw[ids, 1:prediction.shape[1] + 1, -2:]
    return float(np.mean((observed - target) ** 2))


def dr_policy_value(prediction, raw, actions, patient_ids, propensity=1 / 12):
    """Doubly robust mean burden for argmin prediction policy; lower is better."""
    ids = np.asarray(patient_ids, dtype=int)
    scores = prediction.mean(axis=-1)
    chosen = scores.argmin(axis=-1)
    logged = actions[ids, 1:scores.shape[1] + 1]
    outcome = raw[ids, 1:scores.shape[1] + 1, -2:].mean(axis=-1)
    direct = np.take_along_axis(scores, chosen[..., None], axis=-1)[..., 0]
    q_logged = np.take_along_axis(scores, logged[..., None], axis=-1)[..., 0]
    matched = logged == chosen
    return float(np.mean(direct + matched * (outcome - q_logged) / propensity))
