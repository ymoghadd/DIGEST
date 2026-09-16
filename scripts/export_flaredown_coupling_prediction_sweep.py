#!/usr/bin/env python
"""Export predictive-performance deltas from a Flaredown coupling sweep."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


HIGHER_IS_BETTER = (
    "gi_auc",
    "gi_pr",
    "mh_auc",
    "mh_pr",
)
LOWER_IS_BETTER = (
    "gi_brier",
    "mh_brier",
    "gi_ece",
    "mh_ece",
    "gi_burden_mae",
    "mh_short_horizon_burden_mae",
)
COUPLING_METRICS = (
    "lagged_direction_coupling_auc",
    "lagged_direction_coupling_pr",
    "coupling_spearman",
    "explicit_coupling_spearman",
    "direct_gi_to_mh_coupling_spearman",
    "reverse_coupling_spearman",
)
METRICS = HIGHER_IS_BETTER + LOWER_IS_BETTER + COUPLING_METRICS


@dataclass(frozen=True)
class RunKey:
    horizon: str
    variant: str
    deadzone: str
    dir_scale: str
    aux: str

    @property
    def matched_none_key(self) -> "RunKey":
        return RunKey(
            horizon=self.horizon,
            variant="none",
            deadzone=self.deadzone,
            dir_scale=self.dir_scale,
            aux=self.aux,
        )


def _parse_key(path: Path, root: Path) -> RunKey | None:
    rel = path.relative_to(root)
    parts = rel.parts
    if len(parts) != 6 or parts[-1] != "summary.json":
        return None
    horizon, variant, deadzone, dir_scale, aux, _ = parts
    if not horizon.startswith("horizon_"):
        return None
    return RunKey(
        horizon=horizon.removeprefix("horizon_"),
        variant=variant,
        deadzone=deadzone.removeprefix("deadzone_"),
        dir_scale=dir_scale.removeprefix("dir_scale_"),
        aux=aux.removeprefix("aux_"),
    )


def _metric(summary: dict[str, Any], split: str, metric: str) -> float | None:
    value = summary.get("evaluation", {}).get(split, {}).get(metric)
    return float(value) if isinstance(value, int | float) else None


def _signed_delta(metric: str, value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    if metric in LOWER_IS_BETTER:
        return baseline - value
    return value - baseline


def _prediction_delta_score(row: dict[str, Any], split: str) -> float:
    values: list[float] = []
    for metric in HIGHER_IS_BETTER + LOWER_IS_BETTER:
        value = row.get(f"{split}_delta_{metric}")
        if isinstance(value, int | float):
            values.append(float(value))
    return mean(values) if values else 0.0


def _directional_score(row: dict[str, Any], split: str) -> float:
    if row["variant"] == "gi_to_mh":
        metrics = ("mh_auc", "mh_pr", "mh_brier", "mh_ece", "mh_short_horizon_burden_mae")
    elif row["variant"] == "mh_to_gi":
        metrics = ("gi_auc", "gi_pr", "gi_brier", "gi_ece", "gi_burden_mae")
    else:
        metrics = HIGHER_IS_BETTER + LOWER_IS_BETTER
    values = [float(row[f"{split}_delta_{metric}"]) for metric in metrics if isinstance(row.get(f"{split}_delta_{metric}"), int | float)]
    return mean(values) if values else 0.0


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    preferred = [
        "horizon",
        "variant",
        "deadzone",
        "dir_scale",
        "aux",
        "summary_path",
        "validation_prediction_delta_score",
        "validation_directional_delta_score",
        "test_prediction_delta_score",
        "test_directional_delta_score",
    ]
    fieldnames = [key for key in preferred if key in fieldnames] + [key for key in fieldnames if key not in preferred]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["horizon"]), str(row["variant"])), []).append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (horizon, variant), group in sorted(grouped.items()):
        best = max(group, key=lambda row: float(row["validation_directional_delta_score"]))
        aggregate: dict[str, Any] = {
            "horizon": horizon,
            "variant": variant,
            "n_settings": len(group),
            "best_deadzone": best["deadzone"],
            "best_dir_scale": best["dir_scale"],
            "best_aux": best["aux"],
            "best_validation_directional_delta_score": best["validation_directional_delta_score"],
            "best_test_directional_delta_score": best["test_directional_delta_score"],
            "best_validation_prediction_delta_score": best["validation_prediction_delta_score"],
            "best_test_prediction_delta_score": best["test_prediction_delta_score"],
            "best_summary_path": best["summary_path"],
        }
        for metric in HIGHER_IS_BETTER + LOWER_IS_BETTER:
            values = [float(row[f"test_delta_{metric}"]) for row in group if isinstance(row.get(f"test_delta_{metric}"), int | float)]
            aggregate[f"mean_test_delta_{metric}"] = mean(values) if values else None
            aggregate[f"std_test_delta_{metric}"] = pstdev(values) if len(values) > 1 else 0.0
            aggregate[f"best_test_delta_{metric}"] = best.get(f"test_delta_{metric}")
        aggregate_rows.append(aggregate)
    return aggregate_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Flaredown coupling prediction sweep deltas.")
    parser.add_argument("--sweep-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    root = Path(args.sweep_root)
    output_dir = Path(args.output_dir)
    summaries: dict[RunKey, dict[str, Any]] = {}
    paths: dict[RunKey, Path] = {}
    for summary_path in root.glob("horizon_*/*/deadzone_*/dir_scale_*/aux_*/summary.json"):
        key = _parse_key(summary_path, root)
        if key is None:
            continue
        summaries[key] = json.loads(summary_path.read_text(encoding="utf-8"))
        paths[key] = summary_path

    rows: list[dict[str, Any]] = []
    for key, summary in sorted(summaries.items(), key=lambda item: (item[0].horizon, item[0].variant, item[0].deadzone, item[0].dir_scale, item[0].aux)):
        baseline = summaries.get(key.matched_none_key)
        if baseline is None:
            continue
        row: dict[str, Any] = {
            "horizon": key.horizon,
            "variant": key.variant,
            "deadzone": key.deadzone,
            "dir_scale": key.dir_scale,
            "aux": key.aux,
            "summary_path": str(paths[key]),
            "matched_none_summary_path": str(paths[key.matched_none_key]),
        }
        for split in ("validation", "test"):
            for metric in METRICS:
                value = _metric(summary, split, metric)
                base = _metric(baseline, split, metric)
                row[f"{split}_{metric}"] = value
                row[f"{split}_none_{metric}"] = base
                row[f"{split}_delta_{metric}"] = _signed_delta(metric, value, base)
            row[f"{split}_prediction_delta_score"] = _prediction_delta_score(row, split)
            row[f"{split}_directional_delta_score"] = _directional_score(row, split)
        rows.append(row)

    aggregate_rows = _aggregate(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, output_dir / "all_settings.csv")
    _write_csv(aggregate_rows, output_dir / "best_by_variant.csv")
    payload = {
        "sweep_root": str(root),
        "metric_delta_convention": "Positive deltas are better; lower-is-better metrics are sign-flipped against matched none.",
        "all_settings": rows,
        "best_by_variant": aggregate_rows,
    }
    (output_dir / "coupling_prediction_sweep_export.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(output_dir / "all_settings.csv")
    print(output_dir / "best_by_variant.csv")
    print(output_dir / "coupling_prediction_sweep_export.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
