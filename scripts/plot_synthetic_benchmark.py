"""Plot charts from one synthetic benchmark scenario or a benchmark root."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODES = ("combined", "direct_only", "mediated_only", "reverse")


def load(path):
    return json.loads(path.read_text())


def plot_scenario(scenario_dir: Path, output_dir: Path) -> list[Path]:
    results = load(scenario_dir / "results.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = []
    splits = [split for split in ("validation", "test") if split in results["evaluation"]]

    # Existing ablation-based slope and Spearman metrics by split.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    x = np.arange(len(MODES))
    width = 0.8 / max(len(splits), 1)
    for index, split in enumerate(splits):
        metrics = results["evaluation"][split]["existing_ablation_metrics"]
        axes[0].bar(x + (index - (len(splits) - 1) / 2) * width,
                    [metrics[mode]["coupling_slope"] for mode in MODES], width, label=split)
        axes[1].bar(x + (index - (len(splits) - 1) / 2) * width,
                    [metrics[mode]["coupling_spearman"] for mode in MODES], width, label=split)
    axes[0].set_title("Existing ablation coupling slope")
    axes[1].set_title("Existing ablation coupling Spearman")
    for axis in axes:
        axis.set_xticks(x, MODES, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    axes[0].set_ylabel("slope")
    axes[1].set_ylabel("Spearman correlation")
    path = output_dir / "coupling_metrics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plots.append(path)

    # Like-for-like oracle mechanism removal versus fitted-model response.
    fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    x = np.arange(len(MODES))
    width = 0.35
    split = "test" if "test" in results["evaluation"] else splits[-1]
    responses = results["evaluation"][split]["oracle_response_comparison"]
    oracle = [responses[mode]["all_transitions"]["oracle_mean_response"] for mode in MODES]
    fitted = [responses[mode]["all_transitions"]["model_mean_response"] for mode in MODES]
    axis.bar(x - width / 2, oracle, width, label="oracle response")
    axis.bar(x + width / 2, fitted, width, label="model response")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_title(f"Oracle versus fitted ablation response ({split})")
    axis.set_ylabel("mean response")
    axis.set_xticks(x, MODES, rotation=25, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    path = output_dir / "oracle_vs_model_response.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plots.append(path)

    # Transition signal and temporal coverage diagnostics.
    diagnostics = results["diagnostics"].get(split, results["diagnostics"]["all"])
    labels = ["full weight", "downweighted", "warmed history"]
    values = [diagnostics["full_weight_transitions"], diagnostics["downweighted_transitions"],
              diagnostics["usable_after_history_warmup"]]
    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.bar(labels, values, color=("#4c78a8", "#f58518", "#54a24b"))
    axis.set_title(f"Transition diagnostics ({split})")
    axis.set_ylabel("transitions")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    path = output_dir / "transition_diagnostics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plots.append(path)
    return plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Scenario directory or benchmark root")
    parser.add_argument("--output", type=Path, help="Output directory for PNGs")
    args = parser.parse_args()
    scenario_dirs = [args.input] if (args.input / "results.json").exists() else sorted(
        path for path in args.input.iterdir() if (path / "results.json").exists()
    )
    if not scenario_dirs:
        parser.error(f"No results.json found under {args.input}")
    output_root = args.output or args.input / "plots"
    for scenario_dir in scenario_dirs:
        output_dir = output_root if len(scenario_dirs) == 1 else output_root / scenario_dir.name
        paths = plot_scenario(scenario_dir, output_dir)
        print(f"{scenario_dir.name}: {', '.join(str(path) for path in paths)}")


if __name__ == "__main__":
    main()
