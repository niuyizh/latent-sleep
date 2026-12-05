#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch
import transformers
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latent_sleep.engine import LatentEngine
from latent_sleep.experiments import (
    make_split,
    run_e0,
    run_e1,
    run_e2,
    run_e3,
    run_smoke_intervention,
    smoke_subset,
)


def environment_record() -> dict:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_memory": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        "command": sys.argv,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/v0.yaml"))
    parser.add_argument("--stage", choices=["smoke", "e0", "e1", "e2", "e3", "all"], default="smoke")
    parser.add_argument("--model", choices=["latent_sft", "latent_grpo", "all"], default="all")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    problems = make_split(config, ROOT)
    selected_models = list(config["models"]) if args.model == "all" else [args.model]
    env_name = "environment.json" if args.model == "all" else f"environment_{args.model}.json"
    env_path = ROOT / "reports" / env_name
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text(json.dumps(environment_record(), ensure_ascii=False, indent=2), encoding="utf-8")
    for model_key in selected_models:
        model_cfg = config["models"][model_key]
        engine = LatentEngine(
            ROOT / model_cfg["local_dir"],
            device=config["project"]["device"],
            dtype=config["project"]["dtype"],
        )
        try:
            if args.stage == "smoke":
                smoke = smoke_subset(problems, int(config["project"]["smoke_size"]))
                baseline = run_e0(engine, config, ROOT, model_key, smoke, smoke=True)
                run_smoke_intervention(engine, config, ROOT, model_key, baseline)
                continue
            baseline = ROOT / "results" / "baseline" / f"{model_key}.jsonl"
            trajectories = ROOT / "results" / "trajectories" / f"{model_key}.jsonl"
            interpolation = ROOT / "results" / "interpolation" / f"{model_key}.jsonl"
            if args.stage in ("e0", "all"):
                baseline = run_e0(engine, config, ROOT, model_key, problems)
            if args.stage in ("e1", "all"):
                trajectories = run_e1(engine, config, ROOT, model_key, problems)
            if args.stage in ("e2", "all"):
                interpolation = run_e2(engine, config, ROOT, model_key, trajectories)
            if args.stage in ("e3", "all"):
                run_e3(engine, config, ROOT, model_key, trajectories, interpolation)
        finally:
            engine.close()


if __name__ == "__main__":
    main()

