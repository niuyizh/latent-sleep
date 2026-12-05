#!/usr/bin/env bash
set -euo pipefail

gpu_id="${1:-7}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

run_one() {
  local model="$1"
  local protocol="$2"
  echo "[$(date -Iseconds)] start model=${model} protocol=${protocol} gpu=${gpu_id}"
  CUDA_VISIBLE_DEVICES="$gpu_id" ./.conda/bin/python scripts/run_v1.py \
    --config configs/v1.yaml --stage e2 --model "$model" --protocol "$protocol"
  echo "[$(date -Iseconds)] done model=${model} protocol=${protocol}"
}

run_one latent_sft official
run_one latent_sft unified_topk
run_one latent_grpo official
run_one latent_grpo unified_topk

date -Iseconds > results/v1/expanded/E2_COMPLETE
echo "[$(date -Iseconds)] all E2 jobs complete"
