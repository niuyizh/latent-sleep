from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, IO

import yaml


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class GPUState:
    index: int
    uuid: str
    memory_used_mb: int
    memory_total_mb: int
    utilization: int
    compute_pids: tuple[int, ...]


def _run_nvidia_smi(query: str) -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
        check=True,
        text=True,
        capture_output=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def query_gpus() -> list[GPUState]:
    process_map: dict[str, list[int]] = {}
    for line in _run_nvidia_smi("compute-apps=gpu_uuid,pid"):
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2 or fields[1] in {"[Not Supported]", "N/A"}:
            continue
        process_map.setdefault(fields[0], []).append(int(fields[1]))
    states: list[GPUState] = []
    for line in _run_nvidia_smi(
        "gpu=index,uuid,memory.used,memory.total,utilization.gpu"
    ):
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            raise ValueError(f"Unexpected nvidia-smi GPU row: {line!r}")
        index, uuid, used, total, utilization = fields
        states.append(
            GPUState(
                index=int(index),
                uuid=uuid,
                memory_used_mb=int(used),
                memory_total_mb=int(total),
                utilization=int(utilization),
                compute_pids=tuple(sorted(process_map.get(uuid, []))),
            )
        )
    return states


def gpu_is_free(state: GPUState, memory_threshold_mb: int, utilization_threshold: int) -> bool:
    return (
        not state.compute_pids
        and state.memory_used_mb < memory_threshold_mb
        and state.utilization < utilization_threshold
    )


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"jobs": {}, "updated_at": None}
    return json.loads(path.read_text(encoding="utf-8"))


def _pid_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Dispatcher:
    def __init__(self, config_path: Path, *, dry_run: bool = False) -> None:
        self.config_path = config_path
        self.dry_run = dry_run
        self.children: dict[str, tuple[subprocess.Popen[Any], IO[str]]] = {}
        self.free_counts: dict[int, int] = {}
        self._reload_config()
        self.state = _load_json(self.state_path)

    def _reload_config(self) -> None:
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.scheduler = config["scheduler"]
        self.jobs = {job["id"]: job for job in config.get("jobs", []) if job.get("enabled", True)}
        self.state_path = ROOT / self.scheduler["state_path"]

    def _save(self) -> None:
        self.state["updated_at"] = _now()
        _atomic_json(self.state_path, self.state)

    def _sync_job_state(self) -> None:
        job_states = self.state.setdefault("jobs", {})
        for job_id, job in self.jobs.items():
            record = job_states.setdefault(
                job_id,
                {"status": "pending", "attempts": 0, "pid": None, "gpu": None},
            )
            done_path = ROOT / job["done_path"]
            if done_path.exists():
                record.update({"status": "done", "pid": None, "gpu": None})
            elif record.get("status") == "running" and job_id not in self.children:
                if not _pid_alive(record.get("pid")):
                    record.update({"status": "pending", "pid": None, "gpu": None})

    def _poll_children(self) -> None:
        for job_id, (process, log_handle) in list(self.children.items()):
            return_code = process.poll()
            if return_code is None:
                continue
            log_handle.write(f"\n[{_now()}] dispatcher observed exit_code={return_code}\n")
            log_handle.flush()
            log_handle.close()
            record = self.state["jobs"][job_id]
            job = self.jobs[job_id]
            record.update(
                {
                    "last_exit_code": return_code,
                    "finished_at": _now(),
                    "pid": None,
                    "gpu": None,
                }
            )
            if return_code == 0:
                done_path = ROOT / job["done_path"]
                _atomic_json(
                    done_path,
                    {"job_id": job_id, "finished_at": record["finished_at"], "attempts": record["attempts"]},
                )
                record["status"] = "done"
            elif int(record["attempts"]) <= int(job.get("max_retries", 1)):
                record["status"] = "pending"
                record["retry_not_before"] = time.time() + float(job.get("retry_cooldown_seconds", 60))
            else:
                record["status"] = "failed"
            del self.children[job_id]

    def _reserved_gpus(self) -> set[int]:
        return {
            int(record["gpu"])
            for record in self.state.get("jobs", {}).values()
            if record.get("status") == "running" and record.get("gpu") is not None
        }

    def _ready_jobs(self) -> list[dict[str, Any]]:
        ready: list[dict[str, Any]] = []
        now = time.time()
        for job_id, job in self.jobs.items():
            record = self.state["jobs"][job_id]
            if record.get("status") != "pending":
                continue
            if float(record.get("retry_not_before", 0)) > now:
                continue
            if not all((ROOT / dependency).exists() for dependency in job.get("depends_on", [])):
                continue
            ready.append(job)
        return sorted(ready, key=lambda job: (-int(job.get("priority", 0)), job["id"]))

    def _launch(self, job: dict[str, Any], gpu_index: int) -> None:
        job_id = job["id"]
        record = self.state["jobs"][job_id]
        if self.dry_run:
            print(json.dumps({"would_launch": job_id, "gpu": gpu_index}, ensure_ascii=False), flush=True)
            return
        log_path = ROOT / job["log_path"]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8")
        log_handle.write(f"\n[{_now()}] launch gpu={gpu_index} command={json.dumps(job['command'])}\n")
        log_handle.flush()
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        process = subprocess.Popen(
            [str(value) for value in job["command"]],
            cwd=ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        record.update(
            {
                "status": "running",
                "attempts": int(record.get("attempts", 0)) + 1,
                "pid": process.pid,
                "gpu": gpu_index,
                "started_at": _now(),
                "command": job["command"],
                "log_path": job["log_path"],
            }
        )
        self.children[job_id] = (process, log_handle)
        self.free_counts[gpu_index] = 0

    def cycle(self) -> dict[str, Any]:
        self._reload_config()
        self._sync_job_state()
        self._poll_children()
        gpu_states = query_gpus()
        allowed = {int(index) for index in self.scheduler["allowed_gpu_ids"]}
        reserved = self._reserved_gpus()
        for state in gpu_states:
            qualifies = (
                state.index in allowed
                and state.index not in reserved
                and gpu_is_free(
                    state,
                    int(self.scheduler["memory_used_threshold_mb"]),
                    int(self.scheduler["utilization_threshold_percent"]),
                )
            )
            self.free_counts[state.index] = self.free_counts.get(state.index, 0) + 1 if qualifies else 0
        required = int(self.scheduler["free_checks_required"])
        free_gpus = sorted(
            state.index
            for state in gpu_states
            if self.free_counts.get(state.index, 0) >= required and state.index not in reserved
        )
        ready = self._ready_jobs()
        launches: list[dict[str, Any]] = []
        for gpu_index, job in zip(free_gpus, ready):
            launches.append({"job": job["id"], "gpu": gpu_index})
            self._launch(job, gpu_index)
        self.state["last_gpu_snapshot"] = [state.__dict__ for state in gpu_states]
        self._save()
        return {"free_gpus": free_gpus, "ready_jobs": [job["id"] for job in ready], "launches": launches}

    def run(self, *, once: bool = False) -> None:
        while True:
            summary = self.cycle()
            if once:
                print(json.dumps(summary, ensure_ascii=False), flush=True)
                return
            time.sleep(float(self.scheduler["poll_seconds"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dispatch queued experiments only onto truly idle GPUs")
    parser.add_argument("--config", default="configs/gpu_queue.yaml")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    lock_path = ROOT / config["scheduler"]["lock_path"]
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as lock_handle:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("Another V1 GPU dispatcher already holds the lock") from exc
        Dispatcher(config_path, dry_run=args.dry_run).run(once=args.once)


if __name__ == "__main__":
    main()
