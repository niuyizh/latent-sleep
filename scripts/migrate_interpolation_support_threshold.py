#!/usr/bin/env python3
"""Migrate the E2 Top-10 support flag while preserving raw residual evidence."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--threshold", type=float, default=5e-3)
    args = parser.parse_args()
    source_dir = args.root / "results" / "interpolation"
    backup_dir = source_dir / "threshold_1e-4_original"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for model in ("latent_sft", "latent_grpo"):
        path = source_dir / f"{model}.jsonl"
        backup = backup_dir / path.name
        if not backup.exists():
            shutil.copy2(path, backup)
        rows = [json.loads(line) for line in backup.read_text(encoding="utf-8").splitlines() if line]
        for row in rows:
            residual_a = float(row["relative_residual_to_top10_a"])
            residual_b = float(row["relative_residual_to_top10_b"])
            row["support_residual_threshold"] = args.threshold
            row["outside_both_endpoint_top10"] = (
                residual_a > args.threshold and residual_b > args.threshold
            )
        temporary = path.with_suffix(".jsonl.tmp")
        temporary.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        temporary.replace(path)
        print(f"{path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
