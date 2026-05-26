#!/usr/bin/env python
"""Compare lagged-direction horizon results across GBDT coupling suites."""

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
    "gi_pr",
    "mh_pr",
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
    summary_path = root / variant / "summary.json"
    if not summary_path.exists():
        return []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return [dict(summary.get("evaluation", {}).get("test", {}))]


def _load_ibs_rows(root: Path, variant: str) -> list[dict[str, Any]]:
    compare_path = root / variant / "aggregate_compare.json"
    if not compare_path.exists():
        return []
    payload = json.loads(compare_path.read_text(encoding="utf-8"))
    return [dict(run.get("proposed_test", {})) for run in payload.get("runs", [])]


def _load_rows(root: Path, variant: str, source_kind: str) -> list[dict[str, Any]]:
    if source_kind == "analysis":
        return _load_analysis_rows(root, variant)
    if source_kind == "ibs-aggregate":
        return _load_ibs_rows(root, variant)
    if (root / variant / "aggregate_compare.json").exists():
        return _load_ibs_rows(root, variant)
    return _load_analysis_rows(root, variant)


def _write_metric_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["horizon", "variant", "metric", "mean", "std", "n"])
        for row in rows:
            writer.writerow([row["horizon"], row["variant"], row["metric"], row["mean"], row["std"], row["n"]])


def _write_pairwise_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "metric", "from_horizon", "to_horizon", "from_mean", "to_mean", "delta_to_minus_from"])
        for row in rows:
            writer.writerow(
                [
                    row["variant"],
                    row["metric"],
                    row["from_horizon"],
                    row["to_horizon"],
                    row["from_mean"],
                    row["to_mean"],
                    row["delta_to_minus_from"],
                ]
            )


def _plot_metric(rows: list[dict[str, Any]], metric: str, output_dir: Path) -> Path:
    path = output_dir / f"horizon_{metric}.png"
    metric_rows = [row for row in rows if row["metric"] == metric]
    variants = sorted({str(row["variant"]) for row in metric_rows})
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for variant in variants:
        variant_rows = sorted(
            [row for row in metric_rows if row["variant"] == variant],
            key=lambda row: float(row["horizon"]),
        )
        horizons = [float(row["horizon"]) for row in variant_rows]
        means = [float(row["mean"]) for row in variant_rows]
        errors = [float(row["std"]) for row in variant_rows]
        ax.errorbar(horizons, means, yerr=errors, marker="o", linewidth=1.8, capsize=3, label=variant)
    ax.set_title(f"Horizon Comparison: {metric.replace('_', ' ').title()}")
    ax.set_xlabel("Lagged coupling horizon")
    ax.set_ylabel(metric)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _pairwise_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((str(row["variant"]), str(row["metric"])), []).append(row)
    output: list[dict[str, Any]] = []
    for (variant, metric), metric_rows in by_key.items():
        sorted_rows = sorted(metric_rows, key=lambda row: float(row["horizon"]))
        for left in sorted_rows:
            for right in sorted_rows:
                if left["horizon"] == right["horizon"]:
                    continue
                output.append(
                    {
                        "variant": variant,
                        "metric": metric,
                        "from_horizon": left["horizon"],
                        "to_horizon": right["horizon"],
                        "from_mean": left["mean"],
                        "to_mean": right["mean"],
                        "delta_to_minus_from": float(right["mean"]) - float(left["mean"]),
                    }
                )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare GBDT lagged coupling horizons.")
    parser.add_argument("--suite-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-kind", choices=("auto", "analysis", "ibs-aggregate"), default="auto")
    parser.add_argument("--horizons", default="0,2,4,8")
    parser.add_argument("--variants", default="both,gi_to_mh,mh_to_gi,none")
    parser.add_argument("--metrics", default=",".join(METRICS))
    args = parser.parse_args(argv)

    root = Path(args.suite_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    horizons = [item.strip() for item in args.horizons.split(",") if item.strip()]
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    metrics = [item.strip() for item in args.metrics.split(",") if item.strip()]

    aggregate_rows: list[dict[str, Any]] = []
    for horizon in horizons:
        horizon_root = root / f"horizon_{horizon}"
        for variant in variants:
            source_rows = _load_rows(horizon_root, variant, args.source_kind)
            for metric in metrics:
                stats = _summary_stats(source_rows, metric)
                aggregate_rows.append({"horizon": horizon, "variant": variant, "metric": metric, **stats})

    pairwise = _pairwise_rows(aggregate_rows)
    json_path = output / "horizon_comparison_results.json"
    json_path.write_text(
        json.dumps(
            {
                "suite_root": str(root),
                "horizons": horizons,
                "variants": variants,
                "rows": aggregate_rows,
                "pairwise_horizon_deltas": pairwise,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_metric_csv(aggregate_rows, output / "horizon_metric_summary.csv")
    _write_pairwise_csv(pairwise, output / "horizon_pairwise_deltas.csv")
    plot_paths = [_plot_metric(aggregate_rows, metric, output) for metric in metrics]
    print(json_path)
    for path in plot_paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
