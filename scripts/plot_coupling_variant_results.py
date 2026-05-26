#!/usr/bin/env python
"""Plot directional coupling study results from rerunnable GBDT suites."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


METRICS = (
    "gi_auc",
    "mh_auc",
    "gi_brier",
    "mh_brier",
    "gi_burden_mae",
    "gi_burden_delta_mae",
    "mh_short_horizon_burden_mae",
    "mh_short_horizon_delta_mae",
    "coupling_spearman",
    "lagged_direction_coupling_spearman",
    "lagged_direction_coupling_auc",
    "lagged_direction_coupling_pr",
    "reverse_coupling_spearman",
    "combined_explicit_gi_to_mh_coupling_spearman",
    "reverse_explicit_coupling_spearman",
)


def _summary_stats(rows: list[dict[str, Any]], metric: str) -> dict[str, float | int]:
    values = [float(row[metric]) for row in rows if metric in row and row[metric] is not None]
    return {
        "mean": mean(values) if values else 0.0,
        "std": pstdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def _load_analysis_rows(root: Path, variant: str) -> list[dict[str, Any]]:
    summary = json.loads((root / variant / "summary.json").read_text(encoding="utf-8"))
    return [dict(summary.get("evaluation", {}).get("test", {}))]


def _load_ibs_rows(root: Path, variant: str) -> list[dict[str, Any]]:
    payload = json.loads((root / variant / "aggregate_compare.json").read_text(encoding="utf-8"))
    return [dict(run.get("proposed_test", {})) for run in payload.get("runs", [])]


def _load_rows(root: Path, variant: str, source_kind: str) -> list[dict[str, Any]]:
    if source_kind == "analysis":
        return _load_analysis_rows(root, variant)
    if source_kind == "ibs-aggregate":
        return _load_ibs_rows(root, variant)
    if (root / variant / "aggregate_compare.json").exists():
        return _load_ibs_rows(root, variant)
    return _load_analysis_rows(root, variant)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "metric", "mean", "std", "n"])
        for row in rows:
            writer.writerow([row["variant"], row["metric"], row["mean"], row["std"], row["n"]])


def _plot_metric(rows: list[dict[str, Any]], metric: str, output_dir: Path) -> Path:
    metric_rows = [row for row in rows if row["metric"] == metric]
    labels = [row["variant"] for row in metric_rows]
    means = [float(row["mean"]) for row in metric_rows]
    errors = [float(row["std"]) for row in metric_rows]
    path = output_dir / f"{metric}.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"][: len(labels)]
    ax.bar(labels, means, yerr=errors, color=colors, capsize=4)
    ax.set_title(metric.replace("_", " ").title())
    ax.set_xlabel("Coupling variant")
    ax.set_ylabel(metric)
    if metric.endswith("auc") or metric.endswith("brier") or "spearman" in metric:
        ax.axhline(0.0, color="#555555", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot GBDT directional coupling variant results.")
    parser.add_argument("--suite-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-kind", choices=("auto", "analysis", "ibs-aggregate"), default="auto")
    parser.add_argument("--variants", default="both,gi_to_mh,mh_to_gi,none")
    parser.add_argument("--metrics", default=",".join(METRICS))
    args = parser.parse_args(argv)

    root = Path(args.suite_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    metrics = [item.strip() for item in args.metrics.split(",") if item.strip()]

    aggregate_rows: list[dict[str, Any]] = []
    for variant in variants:
        rows = _load_rows(root, variant, args.source_kind)
        for metric in metrics:
            stats = _summary_stats(rows, metric)
            aggregate_rows.append({"variant": variant, "metric": metric, **stats})

    json_path = output / "coupling_variant_results.json"
    json_path.write_text(json.dumps({"suite_root": str(root), "rows": aggregate_rows}, indent=2) + "\n", encoding="utf-8")
    _write_csv(aggregate_rows, output / "coupling_variant_results.csv")
    plot_paths = [_plot_metric(aggregate_rows, metric, output) for metric in metrics]
    print(json_path)
    for path in plot_paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
