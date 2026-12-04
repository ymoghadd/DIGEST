"""Shared figure style for the DIGEST paper figures.

Palette: validated categorical slots (blue, orange, aqua, yellow, magenta) in
fixed order; slots 3-5 are below 3:1 contrast, so every multi-series figure
carries markers plus direct labels or a legend, and every figure ships a CSV.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Figure width in inches: 6.9 for the supplements, 5.15 (the Springer text width) for
# main-text copies, set with DIGEST_FIG_W.
W = float(os.environ.get("DIGEST_FIG_W", "6.9"))
NARROW = W < 6

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
NEUTRAL = "#f0efec"

METHODS = ("gbdt", "doflow", "g_transformer", "g_net", "causal_transformer")
REFERENCE = "population_only"
LABELS = {"gbdt": "DIGEST", "doflow": "DoFlow", "g_transformer": "G-Transformer",
          "g_net": "G-Net", "causal_transformer": "Causal Transformer",
          "population_only": "DIGEST, population only"}
COLORS = {"gbdt": "#2a78d6", "doflow": "#eb6834", "g_transformer": "#1baf7a",
          "g_net": "#eda100", "causal_transformer": "#e87ba4", "population_only": MUTED}
MARKERS = {"gbdt": "o", "doflow": "s", "g_transformer": "^", "g_net": "D",
           "causal_transformer": "v", "population_only": "o"}
SCENARIO_LABELS = ("No Predictive", "Weak", "Moderate")
SCENARIO_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#3987e5", "#9ec5f4", NEUTRAL, "#f4a9a8", "#e34948", "#a32b2a"])


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def cluster_boot(values, clusters, n_boot=2000, seed=50127):
    """Mean with a percentile bootstrap over clusters (seed clusters)."""
    values = np.asarray(values, float)
    if values.size == 0:
        return np.nan, np.nan, np.nan
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(ids))
    counts = np.bincount(inv, minlength=len(ids)).astype(float)
    w = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), n_boot)
    boot = (w @ sums) / np.maximum(w @ counts, 1)
    return values.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def panel_label(ax, text):
    ax.text(-0.02, 1.04, text, transform=ax.transAxes, fontsize=9, fontweight="bold",
            color=INK, ha="right", va="bottom")


SHORT_NAMES = {
    "Apples": "Apple", "Pears": "Pear", "Bananas": "Banana", "Oranges": "Orange",
    "Orange juice": "Orange juice", "Strawberries": "Strawberries", "Tomatoes": "Tomato",
    "Cucumber": "Cucumber", "Onions": "Onion", "Garlic": "Garlic", "Asparagus": "Asparagus",
    "Cauliflower": "Cauliflower", "Mushrooms": "White mushrooms", "Spinach": "Raw spinach",
    "Peas": "Green peas", "Beans": "Kidney beans", "Lentils": "Lentils", "Chickpeas": "Chickpeas",
    "Potatoes": "Boiled potato", "Rice": "White rice", "Pasta": "Wheat pasta", "Milk": "2% milk",
    "Yogurt": "Whole-milk yogurt", "Cheese": "Cheddar cheese", "Chicken": "Chicken breast",
    "Fish": "Atlantic salmon", "Egg": "Hard-boiled egg", "Avocados": "Avocado",
    "Peanut butter": "Peanut butter", "Peppers": "Red bell pepper", "Apricots": "Dried apricots",
    "Plums": "Dried prunes", "Cereals": "Oatmeal", "Oil": "Olive oil",
}


def short_name(name):
    """Readable menu name from the FoodData Central description."""
    if name.startswith("Bread"):
        return "Rye bread" if "rye" in name.lower() else "Whole-wheat bread"
    if name.startswith("Orange juice"):
        return "Orange juice"
    key = name.split("(")[0].split(",")[0].strip()
    return SHORT_NAMES.get(key, key)
