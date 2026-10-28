#!/usr/bin/env python3
"""Run the default pruned GBDT v5 comparison.

The default model is the 195-feature pruned population transition with
factual-prefix online ridge personalization. The population-only reference
can be selected with --patient-method none. Historical full-basis v5
comparisons and versioned v4 scripts remain available for reproduction.
"""
from run_nutrition_fodmap_v5_comparison import main


if __name__ == "__main__":
    main()
