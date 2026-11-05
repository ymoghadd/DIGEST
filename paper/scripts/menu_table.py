"""Emit LaTeX rows for the 36-food menu matrix in dataset_table.tex.

Usage: python menu_table.py DATASET_DIR
Reads food_catalog.json and the short food names from README.md.
Cell symbols: \\fm = measured and positive, \\fz = measured zero, \\fx = missing.
"""

import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
catalog = json.loads((root / "food_catalog.json").read_text())
rows = [l for l in (root / "README.md").read_text().splitlines() if re.match(r"\| \d+ \| \d+ \|", l)]
short = {}
for line in rows:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    name, _, serving = cells[2].partition(" — ")
    short[int(cells[0])] = (name, serving)


def cell(value):
    if value is None:
        return r"\fx"
    return r"\fz" if value == 0 else r"\fm"


lines = []
for i, food in enumerate(catalog["foods"]):
    name, serving = short[i]
    name = name.replace("&", r"\&").replace("%", r"\%")
    serving = serving.replace("1/2", r"\textonehalf{}").replace("%", r"\%")
    fodmap = list(food["fodmap_per_serving_g"].values())
    load = food["quantified_fodmap_load_per_serving_g"]
    load = "n/a" if load is None else f"{load:.2f}"
    flag = r"$^\dagger$" if "structural" in food.get("fodmap_evidence", "") else ""
    lines.append(f"{i} & {name}{flag} & {serving} & " + " & ".join(cell(v) for v in fodmap) + f" & {load}\\\\")
print("\n".join(lines))
