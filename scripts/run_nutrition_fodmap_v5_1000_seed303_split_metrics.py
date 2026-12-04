#!/usr/bin/env python3
"""CLI entry point for the tracked DIGEST v5 model-comparison implementation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digest.synthetic.v5_comparison import main


if __name__ == "__main__":
    main()
