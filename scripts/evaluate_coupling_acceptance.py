#!/usr/bin/env python
"""Accept fixed coupling only after repeated patient-held-out loss improvement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def _load(path: str) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _metric(summary: dict[str, object], split: str, metric: str) -> float:
    evaluation = summary.get("evaluation", {})
    if not isinstance(evaluation, dict):
        raise ValueError("summary is missing evaluation")
    values = evaluation.get(split, {})
    if not isinstance(values, dict) or metric not in values:
        raise ValueError(f"summary is missing evaluation.{split}.{metric}")
    return float(values[metric])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gate fixed coupling using repeated patient-held-out validation loss."
    )
    parser.add_argument("--off-summary", action="append", required=True)
    parser.add_argument("--on-summary", action="append", required=True)
    parser.add_argument("--direction", choices=("gi_to_mh", "mh_to_gi"), required=True)
    parser.add_argument("--minimum-improvement", type=float, default=0.0)
    parser.add_argument("--required-win-fraction", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if len(args.off_summary) != len(args.on_summary):
        raise ValueError("Provide one matched --off-summary and --on-summary per patient split")
    metric = "mh_brier" if args.direction == "gi_to_mh" else "gi_brier"
    rows = []
    for off_path, on_path in zip(args.off_summary, args.on_summary, strict=True):
        off = _load(off_path)
        on = _load(on_path)
        off_loss = _metric(off, "validation", metric)
        on_loss = _metric(on, "validation", metric)
        improvement = off_loss - on_loss
        rows.append({
            "off_summary": off_path,
            "on_summary": on_path,
            "metric": metric,
            "off_validation_loss": off_loss,
            "on_validation_loss": on_loss,
            "improvement": improvement,
            "win": improvement > args.minimum_improvement,
        })

    win_fraction = sum(bool(row["win"]) for row in rows) / len(rows)
    mean_improvement = mean(float(row["improvement"]) for row in rows)
    accepted = (
        mean_improvement > args.minimum_improvement
        and win_fraction >= args.required_win_fraction
    )
    payload = {
        "accepted": accepted,
        "direction": args.direction,
        "validation_loss": metric,
        "mean_improvement": mean_improvement,
        "win_fraction": win_fraction,
        "required_win_fraction": args.required_win_fraction,
        "minimum_improvement": args.minimum_improvement,
        "rule": "coupling is accepted only from repeated patient-held-out validation loss",
        "runs": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
