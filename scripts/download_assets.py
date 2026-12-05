#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

# This host's proxy repeatedly reset the Xet CAS transfer while the ordinary
# Hugging Face resolve/CDN path was stable.  Keep the reproducible downloader on
# that path by default; callers may explicitly override the environment.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import hf_hub_download, snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/v0.yaml"))
    args = parser.parse_args()
    root = args.config.resolve().parents[1]
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    records = {"models": {}, "data": {}}
    for key, item in config["models"].items():
        local_dir = root / item["local_dir"]
        snapshot_download(
            repo_id=item["repo_id"],
            revision=item["revision"],
            local_dir=local_dir,
        )
        records["models"][key] = {
            "repo_id": item["repo_id"],
            "revision": item["revision"],
            "local_dir": local_dir.relative_to(root).as_posix(),
        }
    data = config["data"]
    for key, filename in data["files"].items():
        path = hf_hub_download(
            repo_id=data["repo_id"],
            repo_type="dataset",
            filename=filename,
            revision=data["revision"],
            local_dir=root / "data",
        )
        records["data"][key] = {
            "filename": filename,
            "path": Path(path).relative_to(root).as_posix(),
            "revision": data["revision"],
        }
    metadata = root / "reports" / "assets.json"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metadata)


if __name__ == "__main__":
    main()

