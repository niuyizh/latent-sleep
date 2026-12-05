#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latent_sleep.analysis import load_tables, make_figures, write_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/v0.yaml"))
    parser.parse_args()
    tables = load_tables(ROOT)
    figures = make_figures(tables, ROOT / "figures")
    print(write_report(ROOT, tables, figures))


if __name__ == "__main__":
    main()

