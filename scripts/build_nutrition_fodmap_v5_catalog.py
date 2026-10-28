#!/usr/bin/env python3
"""Build the frozen v5 menu catalog from USDA SR Legacy CSV + sourced FODMAP values.

The numeric FODMAP observations below are transcribed from cited published
tables. Missing values intentionally remain null. This script does not infer
FODMAP amounts from ingredient-family labels.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

NUTRIENTS = [
    ("fat_g", "Total lipid (fat)", "g", 1004),
    ("protein_g", "Protein", "g", 1003),
    ("carbohydrate_g", "Carbohydrate, by difference", "g", 1005),
    ("fiber_g", "Fiber, total dietary", "g", 1079),
    ("sugars_g", "Sugars, Total", "g", 2000),
    ("vitamin_c_mg", "Vitamin C, total ascorbic acid", "mg", 1162),
    ("cholesterol_mg", "Cholesterol", "mg", 1253),
    ("niacin_mg", "Niacin", "mg", 1167),
    ("riboflavin_mg", "Riboflavin", "mg", 1166),
]
# A small number of SR Legacy rows omit values that are structurally zero for
# the food class. Keep these overrides explicit rather than silently turning
# arbitrary missing nutrient values into zero.
STRUCTURAL_ZERO_NUTRIENTS = {
    (168202, 1253): "Cholesterol is absent in this plant food; SR Legacy row omits the field.",
    (171998, 2000): "Total sugars are absent in the selected plain fish item; SR Legacy row omits the field.",
}
FODMAPS = [
    ("excess_fructose_g", "Fructose in excess of glucose", "g"),
    ("fructan_g", "Fructan", "g"),
    ("gos_g", "Galacto-oligosaccharides (GOS)", "g"),
    ("lactose_g", "Lactose", "g"),
    ("sorbitol_g", "Sorbitol", "g"),
    ("mannitol_g", "Mannitol", "g"),
    ("polyols_unresolved_g", "Polyols (subtype unresolved)", "g"),
]

# food id, serving grams, serving label, FODMAP g/100g values, source annotation
MENU = [
    (168202, 169, "1 medium apple", {"excess_fructose_g": 3.32, "fructan_g": .01, "polyols_unresolved_g": .77}, "Liljebo et al. 2020, Supplementary Table 1; apple polyols not split by subtype"),
    (169118, 178, "1 medium pear", {"excess_fructose_g": 3.63, "sorbitol_g": 4.10}, "Liljebo et al. 2020, Supplementary Tables 1 and 6; pear polyol reported as sorbitol"),
    (173944, 118, "1 medium banana", {"excess_fructose_g": 0.0, "fructan_g": .50}, "Liljebo et al. 2020, Supplementary Table 1; mean ripe/firm banana"),
    (169097, 131, "1 medium orange", {"excess_fructose_g": 0.0, "fructan_g": .03}, "Liljebo et al. 2020, Supplementary Table 1; orange values used for clementine as noted there"),
    (169098, 248, "1 cup orange juice", {"excess_fructose_g": 0.0, "fructan_g": 0.0, "gos_g": 0.0, "lactose_g": 0.0, "polyols_unresolved_g": 0.0}, "Liljebo et al. 2020, Supplementary Table 1; analytical method listed as GC"),
    (167762, 152, "1 cup strawberries", {}, "No quantitative FODMAP amount entered: not available in the selected cited table"),
    (170457, 123, "1 medium tomato", {"excess_fructose_g": 0.0, "fructan_g": .09}, "Liljebo et al. 2020, Supplementary Table 1; fructan mean of common/Roma tomatoes"),
    (168409, 52, "1/2 cup sliced cucumber", {"excess_fructose_g": 0.0}, "Liljebo et al. 2020, Supplementary Table 1"),
    (170000, 110, "1 medium onion", {"excess_fructose_g": 0.0, "fructan_g": 6.30}, "Liljebo et al. 2020, Supplementary Tables 1 and 3; bulb onion"),
    (169230, 3, "1 garlic clove", {"fructan_g": 17.40}, "Liljebo et al. 2020, Supplementary Table 3; enzymatic analysis"),
    (168389, 90, "1/2 cup asparagus pieces", {}, "No quantitative FODMAP amount entered: published source gives broad range, not a serving-matched point estimate"),
    (169986, 107, "1 cup chopped cauliflower", {"mannitol_g": 2.96}, "Liljebo et al. 2020, Supplementary Table 6; identified as mannitol"),
    (169251, 70, "1 cup sliced white mushrooms", {"polyols_unresolved_g": 2.74}, "Liljebo et al. 2020, Supplementary Table 6; combined sorbitol and mannitol, not split"),
    (168462, 30, "1 cup raw spinach", {}, "No quantitative FODMAP amount entered: not available in the selected cited table"),
    (170420, 160, "1 cup cooked green peas", {"gos_g": 1.88}, "Liljebo et al. 2020, Supplementary Table 5; source analysis cited there"),
    (173740, 177, "1 cup cooked kidney beans", {"gos_g": 1.44}, "Liljebo et al. 2020, Supplementary Table 5; value for kidney beans"),
    (172421, 198, "1 cup cooked red lentils", {"gos_g": .46}, "Liljebo et al. 2020, Supplementary Table 5; red lentils, boiled"),
    (173800, 164, "1 cup drained canned chickpeas", {}, "No quantitative FODMAP amount entered: source coverage/food match not sufficiently specific for this catalog item"),
    (170440, 167, "1 medium boiled potato", {"excess_fructose_g": 0.0, "fructan_g": 0.0, "gos_g": 0.0, "lactose_g": 0.0, "polyols_unresolved_g": 0.0}, "Liljebo et al. 2020, Supplementary Table 1"),
    (168935, 158, "1 cup cooked white rice", {}, "No quantitative FODMAP amount entered: not available in the selected cited table"),
    (169737, 140, "1 cup cooked wheat pasta", {"fructan_g": .34}, "Liljebo et al. 2020, Supplementary Table 1"),
    (172684, 32, "1 regular slice rye bread", {"excess_fructose_g": .28, "fructan_g": 1.00, "gos_g": .33, "polyols_unresolved_g": .16}, "Liljebo et al. 2020, Supplementary Table 1; 7% fiber whole-grain rye bread example"),
    (172688, 32, "1 slice whole-wheat bread", {"excess_fructose_g": .27, "fructan_g": .79, "gos_g": .57}, "Liljebo et al. 2020, Supplementary Table 1; whole-meal bread values are matched means"),
    (171267, 244, "1 cup 2% milk", {"lactose_g": 4.90}, "Liljebo et al. 2020, Supplementary Table 1; milk lactose value"),
    (171284, 170, "1 container plain whole-milk yogurt", {"lactose_g": 2.70}, "Liljebo et al. 2020, Supplementary Table 1; plain 3% fat yogurt"),
    (173414, 28.35, "1 oz cheddar cheese", {}, "No quantitative lactose amount entered for this specific catalog item"),
    (171477, 86, "1/2 roasted chicken breast, meat only", {"excess_fructose_g": 0.0, "fructan_g": 0.0, "gos_g": 0.0, "lactose_g": 0.0, "sorbitol_g": 0.0, "mannitol_g": 0.0, "polyols_unresolved_g": 0.0}, "Liljebo et al. 2020 excludes non-carbohydrate foods (meat/fish/eggs) from FODMAP database; zero is a source-based structural assumption, not a lab assay of this sample"),
    (171998, 85, "3 oz cooked Atlantic salmon", {"excess_fructose_g": 0.0, "fructan_g": 0.0, "gos_g": 0.0, "lactose_g": 0.0, "sorbitol_g": 0.0, "mannitol_g": 0.0, "polyols_unresolved_g": 0.0}, "Liljebo et al. 2020 excludes non-carbohydrate foods (meat/fish/eggs) from FODMAP database; zero is a source-based structural assumption, not a lab assay of this sample"),
    (173424, 50, "1 large hard-boiled egg", {"excess_fructose_g": 0.0, "fructan_g": 0.0, "gos_g": 0.0, "lactose_g": 0.0, "sorbitol_g": 0.0, "mannitol_g": 0.0, "polyols_unresolved_g": 0.0}, "Liljebo et al. 2020 excludes non-carbohydrate foods (meat/fish/eggs) from FODMAP database; zero is a source-based structural assumption, not a lab assay of this sample"),
    (171705, 50, "1 NLEA serving avocado", {"polyols_unresolved_g": .65}, "Liljebo et al. 2020, Supplementary Table 6; polyol subtype unresolved"),
    (172470, 32, "2 tbsp smooth peanut butter", {}, "No quantitative FODMAP amount entered: not available in the selected cited table"),
    (170108, 92, "1 cup sliced red bell pepper", {"polyols_unresolved_g": .37}, "Liljebo et al. 2020, Supplementary Table 6; polyol not further split in cited table"),
    (173941, 40, "40 g dried apricots", {"sorbitol_g": 6.0}, "Liljebo et al. 2020, Supplementary Table 6; sorbitol"),
    (168162, 40, "40 g dried prunes", {"sorbitol_g": 10.80}, "Liljebo et al. 2020, Supplementary Table 6; sorbitol"),
    (173905, 234, "1 cup cooked oatmeal", {}, "No quantitative FODMAP amount entered: not available in the selected cited table"),
    (171413, 13.5, "1 tbsp olive oil", {"excess_fructose_g": 0.0, "fructan_g": 0.0, "gos_g": 0.0, "lactose_g": 0.0, "sorbitol_g": 0.0, "mannitol_g": 0.0, "polyols_unresolved_g": 0.0}, "Pure oil is a source-based structural zero for carbohydrate FODMAPs; not a lab assay of this serving"),
]

def read_csv(folder: Path, suffix: str):
    path = next(folder.rglob(suffix))
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdc-dir", required=True, type=Path, help="Unzipped USDA SR Legacy CSV folder")
    ap.add_argument("--output", type=Path, default=Path("scripts/data/nutrition_fodmap_v5/food_catalog.json"))
    args = ap.parse_args()
    foods = {int(x["fdc_id"]): x for x in read_csv(args.fdc_dir, "food.csv")}
    nutrients_by_id = {}
    for row in read_csv(args.fdc_dir, "food_nutrient.csv"):
        nutrients_by_id.setdefault(int(row["fdc_id"]), {})[int(row["nutrient_id"])] = float(row["amount"])

    nutrient_specs = NUTRIENTS
    fodmap_specs = FODMAPS
    menu = []
    for food_id, serving_g, serving_label, fodmap_per100, fodmap_source in MENU:
        if food_id not in foods:
            raise KeyError(f"FDC ID {food_id} missing from SR Legacy source")
        source_nutrients = nutrients_by_id[food_id]
        vals = {}
        nutrient_status = {}
        for key, _name, unit, nutrient_id in nutrient_specs:
            raw = source_nutrients.get(nutrient_id)
            if raw is None and (food_id, nutrient_id) in STRUCTURAL_ZERO_NUTRIENTS:
                raw = 0.0
                nutrient_status[key] = "structural_zero; field omitted in SR Legacy"
            else:
                nutrient_status[key] = "SR Legacy reported" if raw is not None else "missing"
            vals[key] = None if raw is None else raw * serving_g / 100.0
        if any(vals[k] is None for k in ("fat_g", "protein_g", "carbohydrate_g", "fiber_g", "sugars_g")):
            missing = [k for k, v in vals.items() if v is None]
            raise ValueError(f"Food {food_id} missing required nutrient values: {missing}")
        fvalues = {key: (None if key not in fodmap_per100 else float(fodmap_per100[key]) * serving_g / 100.0)
                   for key, _, _ in fodmap_specs}
        measured_components = [v for v in fvalues.values() if v is not None]
        total = None if not measured_components else float(sum(measured_components))
        menu.append({
            "food_id": f"FDC:{food_id}", "fdc_id": food_id,
            "name": foods[food_id]["description"],
            "serving_size_g": serving_g, "serving_label": serving_label,
            "serving_basis": "USDA SR Legacy food portion where available; otherwise stated gram serving selected for this synthetic menu",
            "nutrient_amounts_per_100g": {
                key: (None if source_nutrients.get(nid) is None else source_nutrients[nid])
                for key, _, _, nid in nutrient_specs
            },
            "nutrient_amounts_per_serving": vals,
            "nutrient_units": {key: unit for key, _, unit, _ in nutrient_specs},
            "nutrient_missing_mask": {key: int(vals[key] is not None) for key, _, _, _ in nutrient_specs},
            "nutrient_value_status": nutrient_status,
            "fodmap_per_100g_g": {key: (None if key not in fodmap_per100 else float(fodmap_per100[key]))
                                    for key, _, _ in fodmap_specs},
            "fodmap_per_serving_g": fvalues,
            "fodmap_missing_mask": {key: int(fvalues[key] is not None) for key, _, _ in fodmap_specs},
            "quantified_fodmap_load_per_serving_g": total,
            "quantified_fodmap_load_is_partial": bool(total is not None and any(v is None for v in fvalues.values())),
            "fodmap_evidence": fodmap_source,
            "nutrient_source": "USDA FoodData Central SR Legacy, April 2018 release; amounts are reported per 100 g then scaled by serving grams",
        })

    feature_names = [x[0] for x in nutrient_specs] + [x[0] for x in fodmap_specs] + ["quantified_fodmap_load_g"]
    feature_units = {x[0]: x[2] for x in nutrient_specs + fodmap_specs}
    feature_units["quantified_fodmap_load_g"] = "g"
    raw = []
    masks = []
    for food in menu:
        row = list(food["nutrient_amounts_per_serving"].values())
        mask = list(food["nutrient_missing_mask"].values())
        row += list(food["fodmap_per_serving_g"].values())
        mask += list(food["fodmap_missing_mask"].values())
        row += [food["quantified_fodmap_load_per_serving_g"]]
        mask += [int(food["quantified_fodmap_load_per_serving_g"] is not None)]
        raw.append(row); masks.append(mask)
    raw = [[float("nan") if x is None else float(x) for x in row] for row in raw]
    import numpy as np
    raw = np.asarray(raw, float); masks = np.asarray(masks, int)
    means = np.nanmean(raw, axis=0)
    imputed = np.where(np.isnan(raw), means[None, :], raw)
    scales = imputed.std(0)
    scales = np.where(scales < 1e-9, 1.0, scales)
    z = (imputed - means) / scales
    catalog = {
        "dataset_version": "nutrition_fodmap_v5",
        "foods": menu,
        "feature_names": feature_names,
        "feature_units": feature_units,
        "feature_values_per_serving": imputed.tolist(),
        "feature_observed_mask": masks.tolist(),
        "feature_standardization_mean": means.tolist(),
        "feature_standardization_sd": scales.tolist(),
        "standardized_features": z.tolist(),
        "fodmap_categories": [x[0] for x in fodmap_specs],
        "sources": [
            {"citation": "USDA FoodData Central, SR Legacy data files, April 2018 release", "url": "https://fdc.nal.usda.gov/download-datasets/", "usage": "Food descriptions, generic nutrient amounts, and documented portion weights"},
            {"citation": "Liljebo T, Störsrud S, Andreasson A. BMC Nutrition. 2020;6:47. doi:10.1186/s40795-020-00374-3", "url": "https://doi.org/10.1186/s40795-020-00374-3", "supplement": "https://media.springernature.com/original/springer-static/esm/art%3A10.1186%2Fs40795-020-00374-3/MediaObjects/40795_2020_374_MOESM1_ESM.pdf", "usage": "Published food-level quantitative FODMAP concentrations and cited analysis/matching notes"},
            {"citation": "Muir JG et al. Fructan and free fructose content of common Australian vegetables and fruit. J Agric Food Chem. 2007;55:6619–6627. doi:10.1021/jf070623x", "url": "https://doi.org/10.1021/jf070623x", "usage": "Underlying published assays cited in the FODMAP compilation"},
            {"citation": "Muir JG et al. Measurement of short-chain carbohydrates in common Australian vegetables and fruits by HPLC. J Agric Food Chem. 2009;57:554–565. doi:10.1021/jf802700t", "url": "https://doi.org/10.1021/jf802700t", "usage": "Underlying published assays cited in the FODMAP compilation"},
            {"citation": "Biesiekierski JR et al. Quantification of fructans, galacto-oligosaccharides and other short-chain carbohydrates in processed grains and cereals. J Hum Nutr Diet. 2011;24:154–176. doi:10.1111/j.1365-277X.2010.01139.x", "url": "https://doi.org/10.1111/j.1365-277X.2010.01139.x", "usage": "Underlying grain/cereal measurements cited in the FODMAP compilation"},
            {"citation": "Yao CK et al. Dietary sorbitol and mannitol: food content and distinct absorption patterns. J Hum Nutr Diet. 2014;27 Suppl 2:263–275. doi:10.1111/jhn.12144", "url": "https://doi.org/10.1111/jhn.12144", "usage": "Underlying published polyol measurements cited in the FODMAP compilation"},
        ],
        "notes": [
            "Null FODMAP values mean no quantitative value was entered for that food-component pair; they do not mean zero.",
            "Source values are converted from g/100 g to the selected serving by linear mass scaling. Food processing, variety, and preparation may differ from the source sample.",
            "The quantified meal load is the sum of available component values for that serving. It is explicitly partial when one or more components are missing.",
            "For model features, missing numeric cells are imputed to the menu mean so their standardized value is zero; an observed mask is supplied separately. The simulation has no effect associated with an unmeasured component.",
            "Some FODMAP values in the cited compilation are recipe-derived, transferred from a similar food, or summarized across samples; each catalog row carries the compilation's relevant note. Do not describe every numeric value as a direct assay of the exact USDA food sample.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(menu)} foods × {len(feature_names)} features to {args.output}")

if __name__ == "__main__": main()
