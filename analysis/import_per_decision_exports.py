"""Convert the per-decision CSV exports of the neural baselines into per-cohort prediction arrays.

Usage: python -P -E import_per_decision_exports.py EXPORT_DIR DATASET_DIR OUT_DIR

For each cohort, test-split rows are reshaped to (n_test, 29, 36, 2) arrays in the
order of the manifest's test patient IDs (decision_index 1..29 -> t = 0..28).
Writes OUT_DIR/single_step_results/predictions/{cohort}.npz with keys patient_ids,
doflow, g_transformer, g_net, causal_transformer, population_only_export and
selected2d_export (the exported DIGEST variant, kept only for cross-checks).
Checks: complete grid, catalog order, and that the exported top-1 choice equals
the argmin of the equal-weight predicted burden.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEEP = {"doflow": "doflow", "g_transformer": "g_transformer", "g_net": "g_net",
        "causal_transformer": "causal_transformer", "population_only": "population_only_export",
        "selected2d": "selected2d_export"}


def main():
    exp, data, out = map(Path, sys.argv[1:4])
    fmap = pd.read_csv(exp / "per_decision_predictions/food_id_map.csv")
    catalog = json.loads((data / "food_catalog.json").read_text())
    ids = [f["food_id"] for f in catalog["foods"]] if "foods" in catalog else None
    if ids is not None:
        assert list(fmap["food_id"]) == ids, "food order differs from the catalog"
    pdir = out / "single_step_results/predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    gi = [f"pred_gi_food_{k:02d}" for k in range(36)]
    mh = [f"pred_mh_food_{k:02d}" for k in range(36)]
    report = {}
    for f in sorted((exp / "per_decision_predictions").glob("*.csv.gz")):
        cohort = f.name.replace(".csv.gz", "")
        test = np.asarray(json.loads((data / cohort / "manifest.json").read_text())["splits"]["test"], int)
        full = pd.read_csv(f)
        vids = np.asarray(json.loads((data / cohort / "manifest.json").read_text())["splits"]["validation"], int)
        vpos = {p: i for i, p in enumerate(vids)}
        dv = full[full["split"] == "validation"]
        val_arrays = {"validation_patient_ids": vids}
        for key in ("doflow", "g_transformer", "g_net", "causal_transformer"):
            d = dv[dv["method_key"] == key]
            assert len(d) == len(vids) * 29, (cohort, key, "validation", len(d))
            a = np.full((len(vids), 29, 36, 2), np.nan, np.float32)
            r = d["patient_id"].map(vpos).to_numpy(); t = d["decision_index"].to_numpy() - 1
            a[r, t, :, 0] = d[gi].to_numpy(np.float32); a[r, t, :, 1] = d[mh].to_numpy(np.float32)
            assert not np.isnan(a).any()
            val_arrays[key + "_validation"] = a
        df = full[full["split"] == "test"]
        arrays, mism = {"patient_ids": test}, {}
        pos = {p: i for i, p in enumerate(test)}
        for key, name in KEEP.items():
            d = df[df["method_key"] == key]
            assert len(d) == len(test) * 29, (cohort, key, len(d))
            a = np.full((len(test), 29, 36, 2), np.nan, np.float32)
            r = d["patient_id"].map(pos).to_numpy(); t = d["decision_index"].to_numpy() - 1
            a[r, t, :, 0] = d[gi].to_numpy(np.float32); a[r, t, :, 1] = d[mh].to_numpy(np.float32)
            assert not np.isnan(a).any(), (cohort, key)
            choice = np.full((len(test), 29), -1); choice[r, t] = d["predicted_top1_food_id"].to_numpy()
            mism[key] = float((a.mean(-1).argmin(-1) != choice).mean())
            arrays[name] = a
        np.savez_compressed(pdir / f"{cohort}.npz", **arrays, **val_arrays)
        report[cohort] = mism
        print(cohort, {k: round(v, 5) for k, v in mism.items()}, flush=True)
    (out / "single_step_results/import_check.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
