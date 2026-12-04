"""Reproduce frozen Selected 2D predictions using the package implementation.

This audit reads observed cohort arrays, manifests, frozen validation
selections, and already-saved prediction archives. It never loads oracle
outcomes and does not score recommendation accuracy.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HERE = REPO_ROOT / "comparisons" / "food_recommendation_augmented"
ROOT = HERE / "results_selected2d_confirmatory_v4" / "single_step_results"
DATA = HERE / "dataset_serving_scaled_v4_selected2d_confirmatory"
CATALOG = HERE / "dataset_serving_scaled_v4" / "food_catalog.json"
sys.path.insert(0, str(REPO_ROOT / "src"))
from digest.synthetic import selected2d


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    catalog = json.loads(CATALOG.read_text())
    doses, families, response = selected2d.catalog_features(catalog)
    frozen = json.loads((ROOT / "frozen_selection.json").read_text())
    records = []
    for key, selection in frozen["selected_by_cohort"].items():
        folder = DATA / key
        out = ROOT / key
        manifest = json.loads((folder / "manifest.json").read_text())
        observed_path = folder / "observed.npz"
        observed_hash = sha256(observed_path)
        if observed_hash != manifest["observed_sha256"]:
            raise ValueError(f"Observed-data hash mismatch for {key}")
        arrays = np.load(observed_path)
        raw, contexts, actions = (arrays[name] for name in ("raw", "contexts", "actions"))
        train = np.asarray(manifest["splits"]["train"], dtype=int)
        test = np.asarray(manifest["splits"]["test"], dtype=int)

        setting = selection["selected2d"]
        model = selected2d.fit(
            raw, contexts, actions, train,
            float(setting["decay"]), float(setting["ridge"]),
            doses, families, response,
            use_fourier="structured_action_centered",
            rolling_history_window=0,
        )
        model["patient_prior_variance"] *= float(setting["patient_prior_multiplier"])
        prediction, _ = selected2d.predict(
            raw, contexts, actions, test, model, doses, families, response
        )
        saved = np.load(out / "test_predictions_unscored.npz")
        if not np.array_equal(saved["patient_ids"], test):
            raise ValueError(f"Saved test patient order mismatch for {key}")
        reference = saved["selected2d"]
        difference = np.abs(prediction - reference)
        records.append({
            "cohort": key,
            "observed_sha256": observed_hash,
            "selected_setting_index": int(setting["index"]),
            "test_patients": int(len(test)),
            "test_decisions": int(prediction.shape[0] * prediction.shape[1]),
            "max_abs_prediction_difference": float(difference.max(initial=0.0)),
            "mean_abs_prediction_difference": float(difference.mean()),
            "exact_prediction_match": bool(np.array_equal(prediction, reference)),
        })
        print(key, records[-1]["max_abs_prediction_difference"], flush=True)

    report = {
        "purpose": "Package-source reproduction of frozen Selected 2D predictions",
        "package_source": "src/digest/synthetic/selected2d.py",
        "oracle_outcomes_loaded": False,
        "doflow_refit": False,
        "cohorts": records,
        "all_predictions_exact": all(row["exact_prediction_match"] for row in records),
        "max_abs_prediction_difference": max(
            (row["max_abs_prediction_difference"] for row in records), default=0.0
        ),
    }
    path = ROOT / "source_replication_check.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "all_predictions_exact", "max_abs_prediction_difference", "oracle_outcomes_loaded"
    )}, indent=2))


if __name__ == "__main__":
    main()
