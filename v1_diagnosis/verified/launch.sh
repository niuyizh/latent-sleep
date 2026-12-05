#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
run_dir=v1_diagnosis/verified
log_dir=logs/verified-v1
mkdir -p "$log_dir"
exec 9>"$log_dir/run.lock"
flock -n 9 || { echo 'Verified V1 is already running'; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

gpu_for() {
    local gpu="$1" free total uuid
    IFS=, read -r free total uuid < <(
        nvidia-smi -i "$gpu" --query-gpu=memory.free,memory.total,uuid --format=csv,noheader,nounits
    )
    if (( free < total / 4 + 2048 )); then
        echo "GPU $gpu has insufficient free memory for the capped worker" >&2
        return 1
    fi
    printf '%s\n' "${uuid// /}"
}

worker() {
    local gpu="$1" model="$2" shard="$3" count="$4" escape_shard="${5:-}"
    local gpu_uuid
    gpu_uuid=$(gpu_for "$gpu")
    export CUDA_VISIBLE_DEVICES="$gpu_uuid"
    if [[ -n "$escape_shard" ]]; then
        .conda/bin/python "$run_dir/escape.py" --shard "$escape_shard" --shards 2
    fi
    .conda/bin/python "$run_dir/census.py" "$model" --shard "$shard" --shards "$count"
}

.conda/bin/python "$run_dir/freeze.py"
pids=()
if [[ "${1:-}" == --rebalance ]] || compgen -G "$run_dir/outputs/census-grpo-r8-*.jsonl" > /dev/null; then
    assignment=$(.conda/bin/python - <<'PY'
import sys
sys.path.insert(0, 'v1_diagnosis/verified')
from freeze import HERE, MANIFEST, rows
output = HERE / 'outputs'
old = [r for shard in range(5) for r in rows(output / f'census-grpo-{shard}.jsonl')]
done = {row['index'] for row in old}
assert len(done) == len(old)
assert sum(len(rows(output / f'census-sft-{i}.jsonl')) for i in range(3)) == 300
assert sum(len(rows(output / f'escape-{i}.jsonl')) for i in range(2)) == 312
remaining = [r['index'] for r in rows(MANIFEST) if r['index'] not in done]
for gpu in range(8):
    print(','.join(str(i) for i in remaining if i % 8 == gpu) or '-')
PY
)
    mapfile -t partitions <<< "$assignment"
    for gpu in 0 1 2 3 4 5 6 7; do
        indices="${partitions[$gpu]}"
        if [[ "$indices" == '-' ]]; then continue; fi
        (
            CUDA_VISIBLE_DEVICES=$(gpu_for "$gpu")
            export CUDA_VISIBLE_DEVICES
            .conda/bin/python "$run_dir/census.py" grpo --indices "$indices" \
                --output "$run_dir/outputs/census-grpo-r8-$gpu.jsonl"
        ) >> "$log_dir/grpo-r8-$gpu.log" 2>&1 & pids+=("$!")
    done
else
worker 0 sft 0 3 >> "$log_dir/sft-0.log" 2>&1 & pids+=("$!")
worker 1 sft 1 3 >> "$log_dir/sft-1.log" 2>&1 & pids+=("$!")
worker 2 sft 2 3 >> "$log_dir/sft-2.log" 2>&1 & pids+=("$!")
worker 3 grpo 0 5 >> "$log_dir/grpo-0.log" 2>&1 & pids+=("$!")
worker 4 grpo 1 5 >> "$log_dir/grpo-1.log" 2>&1 & pids+=("$!")
worker 5 grpo 2 5 >> "$log_dir/grpo-2.log" 2>&1 & pids+=("$!")
worker 6 grpo 3 5 0 >> "$log_dir/grpo-3.log" 2>&1 & pids+=("$!")
worker 7 grpo 4 5 1 >> "$log_dir/grpo-4.log" 2>&1 & pids+=("$!")
fi

status=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then status=1; fi
done
if (( status != 0 )); then
    echo 'A worker failed. Inspect the per-worker logs and rerun the launcher to resume.' >&2
    exit "$status"
fi
.conda/bin/python "$run_dir/summarize.py"
