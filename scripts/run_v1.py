from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latent_sleep.engine import LatentEngine
from latent_sleep.v1 import run_v1_e0, run_v1_e1, run_v1_e2, run_v1_e3, run_v1_e4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run incremental V1 latent-stall experiments")
    parser.add_argument("--config", default="configs/v1.yaml")
    parser.add_argument("--stage", choices=("e0", "e1", "e0e1", "e2", "e2-smoke", "e3", "e4"), required=True)
    parser.add_argument("--model", choices=("latent_sft", "latent_grpo"), default="latent_grpo")
    parser.add_argument("--protocol", choices=("official", "unified_topk"), default="official")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = ROOT
    with (root / args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    model_path = root / config["models"][args.model]["local_dir"]
    engine = LatentEngine(
        model_path,
        device=config["project"]["device"],
        dtype=config["project"]["dtype"],
    )
    try:
        if args.stage in {"e0", "e0e1"}:
            print(run_v1_e0(engine, config, root), flush=True)
        if args.stage in {"e1", "e0e1"}:
            print(run_v1_e1(engine, config, root), flush=True)
        if args.stage in {"e2", "e2-smoke"}:
            print(
                run_v1_e2(
                    engine,
                    config,
                    root,
                    args.model,
                    args.protocol,
                    smoke=args.stage == "e2-smoke",
                ),
                flush=True,
            )
        if args.stage == "e3":
            print(
                run_v1_e3(
                    engine,
                    config,
                    root,
                    args.model,
                    args.protocol,
                    shard_index=args.shard_index,
                    num_shards=args.num_shards,
                ),
                flush=True,
            )
        if args.stage == "e4":
            if args.model != "latent_grpo":
                raise ValueError("V1-E4 stall recovery currently targets latent_grpo only")
            print(
                run_v1_e4(
                    engine,
                    config,
                    root,
                    args.protocol,
                    shard_index=args.shard_index,
                    num_shards=args.num_shards,
                ),
                flush=True,
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
