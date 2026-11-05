"""Graphical abstract for the JBI submission (horizontal, >= 1328 px wide, readable at 13 cm).

Usage: python -P -E graphical_abstract.py OUT_DIR
Numbers are the development-cohort results (seeds 303101-303115; 675 test patients).
"""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("figstyle", Path(__file__).with_name("figstyle.py"))
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TOP1 = (("GBDT", 38.5, "gbdt"), ("Causal\nTransformer", 31.9, "causal_transformer"),
        ("G-Net", 29.1, "g_net"), ("DoFlow", 28.7, "doflow"), ("G-Trans-\nformer", 27.8, "g_transformer"))


def box(ax, x, y, w, h, title, body, face, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.025",
                                facecolor=face, edgecolor=edge, lw=1.0))
    ax.text(x + w / 2, y + h - 0.06, title, ha="center", va="top", fontsize=8.2, fontweight="bold", color=fs.INK)
    ax.text(x + w / 2, y + h / 2 - 0.06, body, ha="center", va="center", fontsize=6.8, color=fs.INK2,
            linespacing=1.3)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=11, lw=1.3,
                                 color=fs.COLORS["gbdt"]))


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fs.apply()
    fig = plt.figure(figsize=(5.12, 2.3))  # 13 cm wide
    ax = fig.add_axes([0, 0, 0.64, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    ax.text(0.02, 0.95, "Gut-Brain Diet Twin (GBDT)", fontsize=9.5, fontweight="bold", color=fs.INK, va="top")
    ax.text(0.02, 0.86, "Which food should this patient eat next, for GI and mental-health symptoms?",
            fontsize=6.6, color=fs.INK2, va="top")
    y, h, w = 0.16, 0.56, 0.29
    box(ax, 0.02, y, w, h, "Inputs", "Current GI and MH\nsymptoms, context\n\n36 foods x 16\nnutrient and FODMAP\ndescriptors",
        "#f4f8fd", "#9ec5f4")
    box(ax, 0.355, y, w, h, "Shared model", "Ridge transition over\nnamed food features\n\n+ patient layer:\nonline ridge over the\nsame 16 properties",
        "#ebf2fa", fs.COLORS["gbdt"])
    box(ax, 0.69, y, w, h, "Output", "Next-step GI and MH\nfor every food\n\nFoods ranked by\nexpected burden",
        "#f4f8fd", "#9ec5f4")
    arrow(ax, 0.315, 0.35, y + h / 2)
    arrow(ax, 0.65, 0.685, y + h / 2)
    ax.text(0.5, 0.06, "Predict all foods first, then learn from the observed outcome",
            ha="center", fontsize=6.3, color=fs.INK2, style="italic")

    bx = fig.add_axes([0.785, 0.2, 0.19, 0.6])
    labels = [t[0] for t in TOP1][::-1]
    vals = [t[1] for t in TOP1][::-1]
    colors = [fs.COLORS[t[2]] if t[2] == "gbdt" else fs.AXIS for t in TOP1][::-1]
    bx.barh(range(5), vals, color=colors, height=0.62, lw=0)
    for i, v in enumerate(vals):
        bx.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=6.4,
                color=fs.INK if labels[i] == "GBDT" else fs.INK2,
                fontweight="bold" if labels[i] == "GBDT" else "normal")
    bx.set_yticks(range(5)); bx.set_yticklabels(labels, fontsize=6.2)
    bx.set_xlim(0, 48); bx.set_xticks([])
    for s in ("bottom", "left"):
        bx.spines[s].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.grid(False)
    bx.set_title("Matches the oracle-best\nfood (top-1, 675 patients)", fontsize=6.8, loc="left", color=fs.INK)
    bx.text(0, -0.85, "Regret 39-49% lower", fontsize=6.6, color=fs.COLORS["gbdt"], fontweight="bold",
            transform=bx.get_yaxis_transform())
    fig.savefig(out / "graphical_abstract.pdf")
    fig.savefig(out / "graphical_abstract.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()
