from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from .data import Problem, build_split, write_split
from .engine import GenerationSettings, LatentEngine, Trace
from .result_paths import record_result_path, resolve_result_path


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_result_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid result JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def completed_keys(path: Path, fields: tuple[str, ...]) -> set[tuple[Any, ...]]:
    return {tuple(row.get(field) for field in fields) for row in read_result_rows(path)}


def make_split(config: dict[str, Any], root: Path) -> list[Problem]:
    data_config = config["data"]
    paths = {name: root / "data" / filename for name, filename in data_config["files"].items()}
    split = build_split(paths, int(config["project"]["sample_size"]), int(config["project"]["seed"]))
    split_path = root / "results" / "split.jsonl"
    if split_path.exists():
        existing = [Problem(**row) for row in read_result_rows(split_path)]
        if [item.problem_id for item in existing] != [item.problem_id for item in split]:
            raise ValueError(f"Existing split does not match config: {split_path}")
        return existing
    write_split(split_path, split)
    return split


def smoke_subset(problems: list[Problem], count: int) -> list[Problem]:
    selected: list[Problem] = []
    seen: set[str] = set()
    for problem in problems:
        if problem.dataset not in seen:
            selected.append(problem)
            seen.add(problem.dataset)
    for problem in problems:
        if len(selected) >= count:
            break
        if problem not in selected:
            selected.append(problem)
    return selected[:count]


def settings_from_config(config: dict[str, Any], model_key: str, noise: bool) -> GenerationSettings:
    generation = config["generation"]
    return GenerationSettings(
        max_latent_steps=int(generation["max_latent_steps"]),
        max_explicit_tokens=int(generation["max_explicit_tokens"]),
        top_k=int(generation["top_k"]),
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
        add_gumbel_noise=noise,
        gumbel_temperature=float(generation["gumbel_temperature"]),
        noise_scale=float(generation["noise_scale"]),
        use_one_sided_gumbel=bool(generation["use_one_sided_gumbel"]),
        noise_mode="grpo_nucleus" if model_key == "latent_grpo" else "sft_topk",
    )


def _trace_id(stage: str, model_key: str, problem_id: str, noise: bool, path_index: int) -> str:
    safe_problem = problem_id.replace(":", "-")
    return f"{stage}__{model_key}__{safe_problem}__noise{int(noise)}__path{path_index}"


def save_trace(
    trace: Trace,
    row: dict[str, Any],
    tensor_dir: Path,
    trace_id: str,
    root: Path,
) -> dict[str, Any]:
    tensor_dir.mkdir(parents=True, exist_ok=True)
    tensor_path = tensor_dir / f"{trace_id}.pt"
    torch.save(trace.tensors(), tensor_path)
    output = dict(row)
    output.update(trace.summary())
    output["trace_id"] = trace_id
    output["tensor_path"] = record_result_path(tensor_path, root)
    return output


def run_e0(
    engine: LatentEngine,
    config: dict[str, Any],
    root: Path,
    model_key: str,
    problems: Iterable[Problem],
    smoke: bool = False,
) -> Path:
    output_path = root / "results" / "baseline" / f"{model_key}{'_smoke' if smoke else ''}.jsonl"
    keys = completed_keys(output_path, ("problem_id", "noise", "seed"))
    base_seed = int(config["project"]["seed"])
    for problem_index, problem in enumerate(problems):
        for noise in (False, True):
            seed = base_seed + problem_index * 1000 + int(noise) * 100
            key = (problem.problem_id, noise, seed)
            if key in keys:
                continue
            settings = settings_from_config(config, model_key, noise)
            trace = engine.generate(problem.problem, seed, settings, gold=problem.gold)
            row = save_trace(
                trace,
                {
                    "stage": "E0-smoke" if smoke else "E0",
                    "model": model_key,
                    "problem_id": problem.problem_id,
                    "dataset": problem.dataset,
                    "gold": problem.gold,
                    "noise": noise,
                },
                root / "results" / "baseline" / "tensors",
                _trace_id("e0smoke" if smoke else "e0", model_key, problem.problem_id, noise, 0),
                root,
            )
            append_jsonl(output_path, row)
            keys.add(key)
    return output_path


def run_smoke_intervention(
    engine: LatentEngine,
    config: dict[str, Any],
    root: Path,
    model_key: str,
    baseline_path: Path,
) -> Path:
    output_path = root / "results" / "interpolation" / f"{model_key}_smoke.jsonl"
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path
    candidates = [row for row in read_result_rows(baseline_path) if row["noise"] and row["latent_steps"] > 0]
    if not candidates:
        append_jsonl(output_path, {"model": model_key, "status": "no-latent-candidate"})
        return output_path
    source = candidates[0]
    tensor = torch.load(resolve_result_path(source["tensor_path"], root), map_location="cpu", weights_only=False)
    problem_row = next(
        row for row in read_result_rows(root / "results" / "split.jsonl") if row["problem_id"] == source["problem_id"]
    )
    prefix = engine.replay_prefix(problem_row["problem"], tensor["latent_embeddings"], 0)
    settings = settings_from_config(config, model_key, True)
    continuation = engine.continue_from_embedding(
        prefix,
        tensor["latent_embeddings"][0],
        int(source["seed"]),
        settings,
        gold=source["gold"],
        rng_state=tensor["rng_after_embedding"][0],
    )
    replayed_latent = torch.stack(continuation.latent_embeddings).bfloat16()
    latent_reproduced = replayed_latent.shape == tensor["latent_embeddings"].shape and torch.equal(
        replayed_latent, tensor["latent_embeddings"]
    )
    explicit_reproduced = continuation.explicit_ids == tensor["explicit_ids"].tolist()
    append_jsonl(
        output_path,
        {
            "model": model_key,
            "problem_id": source["problem_id"],
            "source_trace": source["trace_id"],
            "source_answer": source["predicted_answer"],
            "replayed_answer": continuation.predicted_answer,
            "answer_reproduced": continuation.predicted_answer == source["predicted_answer"],
            "latent_reproduced": latent_reproduced,
            "explicit_reproduced": explicit_reproduced,
            "full_reproduced": latent_reproduced and explicit_reproduced,
            "source_correct": source["correct"],
            "replayed_correct": continuation.correct,
            "prefix_forward_steps": prefix.forward_steps,
            "continuation_forward_steps": continuation.forward_steps,
        },
    )
    return output_path


def run_e1(
    engine: LatentEngine,
    config: dict[str, Any],
    root: Path,
    model_key: str,
    problems: Iterable[Problem],
) -> Path:
    output_path = root / "results" / "trajectories" / f"{model_key}.jsonl"
    keys = completed_keys(output_path, ("problem_id", "path_index", "seed"))
    base_seed = int(config["project"]["seed"]) + 10_000_000
    paths_per_problem = int(config["e1"]["paths_per_problem"])
    layer_budget = int(config["e1"]["intermediate_layer_examples_per_model"])
    captured = sum(bool(row.get("capture_layers")) for row in read_result_rows(output_path))
    for problem_index, problem in enumerate(problems):
        for path_index in range(paths_per_problem):
            seed = base_seed + problem_index * 100_000 + path_index
            key = (problem.problem_id, path_index, seed)
            if key in keys:
                continue
            settings = settings_from_config(config, model_key, True)
            capture_layers = captured < layer_budget and path_index == 0
            trace = engine.generate(
                problem.problem,
                seed,
                settings,
                gold=problem.gold,
                capture_layers=capture_layers,
            )
            row = save_trace(
                trace,
                {
                    "stage": "E1",
                    "model": model_key,
                    "problem_id": problem.problem_id,
                    "dataset": problem.dataset,
                    "gold": problem.gold,
                    "noise": True,
                    "path_index": path_index,
                    "capture_layers": capture_layers,
                },
                root / "results" / "trajectories" / "tensors" / model_key,
                _trace_id("e1", model_key, problem.problem_id, True, path_index),
                root,
            )
            append_jsonl(output_path, row)
            keys.add(key)
            captured += int(capture_layers)
    return output_path


def _load_problem_map(root: Path) -> dict[str, dict[str, Any]]:
    return {row["problem_id"]: row for row in read_result_rows(root / "results" / "split.jsonl")}


def _first_divergence(a: torch.Tensor, b: torch.Tensor, threshold: float) -> int | None:
    common = min(len(a), len(b))
    for index in range(common):
        cosine = float(F.cosine_similarity(a[index].float(), b[index].float(), dim=0).item())
        if cosine < threshold:
            return index
    return None


def _convex_support_residual(
    vector: torch.Tensor, support_ids: torch.Tensor, embedding_weight: torch.Tensor
) -> float:
    ids = support_ids.to(device=embedding_weight.device, dtype=torch.long)
    support = embedding_weight[ids].detach().float().cpu().numpy()
    target = vector.detach().float().cpu().numpy()
    count = support.shape[0]
    objective = lambda weights: float(np.square(weights @ support - target).sum())
    result = minimize(
        objective,
        np.full(count, 1.0 / count),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 100, "ftol": 1e-9},
    )
    residual = math.sqrt(max(0.0, float(result.fun)))
    norm = max(1e-12, float(np.linalg.norm(target)))
    return residual / norm


def select_correct_pairs(
    trajectory_path: Path,
    max_pairs: int,
    threshold: float,
) -> list[tuple[dict[str, Any], dict[str, Any], int, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in read_result_rows(trajectory_path):
        if row.get("correct") and row.get("latent_steps", 0) > 0:
            grouped.setdefault(row["problem_id"], []).append(row)
    pairs: list[tuple[dict[str, Any], dict[str, Any], int, float]] = []
    for rows in grouped.values():
        candidates: list[tuple[float, dict[str, Any], dict[str, Any], int]] = []
        tensors = {
            row["trace_id"]: torch.load(resolve_result_path(row["tensor_path"], root), map_location="cpu", weights_only=False)
            for row in rows
        }
        for a_index in range(len(rows)):
            for b_index in range(a_index + 1, len(rows)):
                a, b = rows[a_index], rows[b_index]
                ea = tensors[a["trace_id"]]["latent_embeddings"]
                eb = tensors[b["trace_id"]]["latent_embeddings"]
                divergence = _first_divergence(ea, eb, threshold)
                if divergence is None:
                    continue
                distance = float(torch.linalg.vector_norm(ea[divergence].float() - eb[divergence].float()).item())
                candidates.append((distance, a, b, divergence))
        if candidates:
            distance, a, b, divergence = max(candidates, key=lambda item: item[0])
            pairs.append((a, b, divergence, distance))
        if len(pairs) >= max_pairs:
            break
    return pairs


def run_e2(
    engine: LatentEngine,
    config: dict[str, Any],
    root: Path,
    model_key: str,
    trajectory_path: Path,
) -> Path:
    output_path = root / "results" / "interpolation" / f"{model_key}.jsonl"
    key_fields = ("pair_id", "alpha", "trial", "rng_mode")
    keys = completed_keys(output_path, key_fields)
    e2 = config["e2"]
    pairs = select_correct_pairs(
        trajectory_path,
        int(e2["max_pairs_per_model"]),
        float(e2["divergence_cosine_threshold"]),
    )
    problem_map = _load_problem_map(root)
    base_seed = int(config["project"]["seed"]) + 20_000_000
    for pair_index, (a, b, divergence, distance) in enumerate(pairs):
        pair_id = f"{model_key}:{a['problem_id']}:{a['path_index']}-{b['path_index']}:{divergence}"
        ta = torch.load(resolve_result_path(a["tensor_path"], root), map_location="cpu", weights_only=False)
        tb = torch.load(resolve_result_path(b["tensor_path"], root), map_location="cpu", weights_only=False)
        ea = ta["latent_embeddings"][divergence].float()
        eb = tb["latent_embeddings"][divergence].float()
        problem = problem_map[a["problem_id"]]
        prefix = engine.replay_prefix(problem["problem"], ta["latent_embeddings"], divergence)
        prefix_dir = root / "results" / "interpolation" / "prefix_states" / model_key
        prefix_dir.mkdir(parents=True, exist_ok=True)
        prefix_path = prefix_dir / f"pair_{pair_index:03d}.pt"
        if not prefix_path.exists():
            torch.save(
                {
                    "pair_id": pair_id,
                    "problem_id": a["problem_id"],
                    "divergence_step": divergence,
                    "attention_length": prefix.attention_length,
                    "forward_steps": prefix.forward_steps,
                    "shared_latent_embeddings": ta["latent_embeddings"][:divergence],
                    "past_key_values": engine.cache_to_cpu(prefix.cache),
                },
                prefix_path,
            )
        base_settings = settings_from_config(config, model_key, True)
        settings = replace(base_settings, max_latent_steps=max(1, base_settings.max_latent_steps - divergence))
        support_a = ta["topk_ids"][divergence]
        support_b = tb["topk_ids"][divergence]
        union_support = torch.unique(torch.cat([support_a, support_b])).numel()
        support_metrics: dict[float, tuple[float, float]] = {}
        jobs: list[tuple[float, int, str, dict[str, Any] | None]] = []
        for alpha in [float(value) for value in e2["alphas"]]:
            for trial in range(int(e2["continuations_per_alpha"])):
                jobs.append((alpha, trial, "new_seed", None))
        jobs.extend(
            [
                (0.0, -1, "original_rng", ta["rng_after_embedding"][divergence]),
                (1.0, -1, "original_rng", tb["rng_after_embedding"][divergence]),
            ]
        )
        for alpha, trial, rng_mode, rng_state in jobs:
            key = (pair_id, alpha, trial, rng_mode)
            if key in keys:
                continue
            mixed = (1.0 - alpha) * ea + alpha * eb
            if alpha not in support_metrics:
                support_metrics[alpha] = (
                    _convex_support_residual(mixed, support_a, engine.embedding.weight),
                    _convex_support_residual(mixed, support_b, engine.embedding.weight),
                )
            residual_a, residual_b = support_metrics[alpha]
            seed = base_seed + pair_index * 100_000 + int(round(alpha * 1000)) * 10 + max(0, trial)
            continuation = engine.continue_from_embedding(
                prefix,
                mixed,
                seed,
                settings,
                gold=problem["gold"],
                rng_state=rng_state,
            )
            endpoint_source = a if alpha == 0 else b if alpha == 1 else None
            endpoint_tensor = ta if alpha == 0 else tb if alpha == 1 else None
            endpoint_latent_reproduced = None
            endpoint_explicit_reproduced = None
            if endpoint_source is not None and endpoint_tensor is not None and rng_mode == "original_rng":
                continued_latent = torch.stack(continuation.latent_embeddings).bfloat16()
                expected_latent = endpoint_tensor["latent_embeddings"][divergence:]
                endpoint_latent_reproduced = (
                    continued_latent.shape == expected_latent.shape
                    and torch.equal(continued_latent, expected_latent)
                )
                endpoint_explicit_reproduced = continuation.explicit_ids == endpoint_tensor["explicit_ids"].tolist()
            append_jsonl(
                output_path,
                {
                    "stage": "E2",
                    "model": model_key,
                    "pair_id": pair_id,
                    "problem_id": a["problem_id"],
                    "trace_a": a["trace_id"],
                    "trace_b": b["trace_id"],
                    "prefix_state_path": record_result_path(prefix_path, root),
                    "divergence_step": divergence,
                    "endpoint_distance": distance,
                    "alpha": alpha,
                    "trial": trial,
                    "rng_mode": rng_mode,
                    "seed": seed,
                    "union_support_size": int(union_support),
                    "mixed_norm": float(torch.linalg.vector_norm(mixed).item()),
                    "relative_residual_to_top10_a": residual_a,
                    "relative_residual_to_top10_b": residual_b,
                    # Endpoint reconstructions themselves show ~0.2% normalized
                    # residual from BF16 accumulation plus the numerical SLSQP
                    # projection.  Use 0.5% as the empirical numerical floor;
                    # raw residuals remain the primary evidence in the record.
                    "support_residual_threshold": 5e-3,
                    "outside_both_endpoint_top10": residual_a > 5e-3 and residual_b > 5e-3,
                    "correct": continuation.correct,
                    "predicted_answer": continuation.predicted_answer,
                    "explicit_text": continuation.explicit_text,
                    "latent_steps_after_intervention": len(continuation.latent_embeddings),
                    "explicit_tokens": len(continuation.explicit_ids),
                    "continuation_forward_steps": continuation.forward_steps,
                    "prefix_forward_steps": prefix.forward_steps,
                    "total_forward_steps": prefix.forward_steps + continuation.forward_steps,
                    "elapsed_seconds": continuation.elapsed_seconds,
                    "format_error": continuation.format_error,
                    "truncated_latent": continuation.truncated_latent,
                    "truncated_explicit": continuation.truncated_explicit,
                    "endpoint_answer_reproduced": (
                        None
                        if endpoint_source is None or rng_mode != "original_rng"
                        else continuation.predicted_answer == endpoint_source["predicted_answer"]
                    ),
                    "endpoint_latent_reproduced": endpoint_latent_reproduced,
                    "endpoint_explicit_reproduced": endpoint_explicit_reproduced,
                    "endpoint_full_reproduced": (
                        None
                        if endpoint_latent_reproduced is None
                        else endpoint_latent_reproduced and endpoint_explicit_reproduced
                    ),
                },
            )
            keys.add(key)
    if not pairs and not output_path.exists():
        append_jsonl(output_path, {"stage": "E2", "model": model_key, "status": "no-valid-correct-pair"})
    return output_path


def _e2_gate_passed(e2_path: Path) -> bool:
    endpoint_rows = [
        row
        for row in read_result_rows(e2_path)
        if row.get("rng_mode") == "original_rng" and row.get("endpoint_answer_reproduced") is not None
    ]
    return len(endpoint_rows) >= 2 and all(
        row.get("endpoint_full_reproduced", row["endpoint_answer_reproduced"])
        for row in endpoint_rows
    )


def run_e3(
    engine: LatentEngine,
    config: dict[str, Any],
    root: Path,
    model_key: str,
    trajectory_path: Path,
    e2_path: Path,
) -> Path:
    output_path = root / "results" / "recovery" / f"{model_key}.jsonl"
    if not _e2_gate_passed(e2_path):
        if not output_path.exists():
            append_jsonl(output_path, {"stage": "E3", "model": model_key, "status": "blocked-by-e2-endpoint-gate"})
        return output_path
    rows = read_result_rows(trajectory_path)
    correct_by_problem: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("correct") and row.get("latent_steps", 0) > 0:
            correct_by_problem.setdefault(row["problem_id"], []).append(row)
    # Select across distinct tasks.  Row-order slicing would take all eight paths
    # from the first hard problem, defeating the position/recovery comparison and
    # often leaving no same-prompt correct branch for the Oracle-D diagnostic.
    failure_by_problem: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("correct") is False and row.get("latent_steps", 0) > 0:
            failure_by_problem.setdefault(row["problem_id"], []).append(row)
    problem_order = sorted(
        failure_by_problem,
        key=lambda problem_id: (
            problem_id not in correct_by_problem,
            failure_by_problem[problem_id][0].get("dataset", ""),
            problem_id,
        ),
    )
    failures = [failure_by_problem[problem_id][0] for problem_id in problem_order]
    failures = failures[: int(config["e3"]["max_failures_per_model"])]
    keys = completed_keys(output_path, ("failure_trace", "method", "position", "trial"))
    problems = _load_problem_map(root)
    e3 = config["e3"]
    settings = settings_from_config(config, model_key, True)
    base_seed = int(config["project"]["seed"]) + 30_000_000
    trials = int(e3["continuations_per_method"])
    for failure_index, failure in enumerate(failures):
        tensor = torch.load(resolve_result_path(failure["tensor_path"], root), map_location="cpu", weights_only=False)
        problem = problems[failure["problem_id"]]
        for trial in range(trials):
            key = (failure["trace_id"], "A", -1.0, trial)
            if key not in keys:
                seed = base_seed + failure_index * 100_000 + trial
                result = engine.generate(problem["problem"], seed, settings, gold=problem["gold"])
                append_jsonl(output_path, {
                    "stage": "E3", "model": model_key, "failure_trace": failure["trace_id"],
                    "source_trace": failure["trace_id"], "source_correct": False,
                    "problem_id": failure["problem_id"], "method": "A", "position": -1.0,
                    "position_index": 0, "trial": trial, "seed": seed, "correct": result.correct,
                    "predicted_answer": result.predicted_answer, "additional_forward_steps": result.forward_steps,
                    "total_forward_steps": result.forward_steps,
                    "representation_change": None,
                })
                keys.add(key)
        length = len(tensor["latent_embeddings"])
        for position_fraction in [float(x) for x in e3["positions"]]:
            position = min(length - 1, int(round(position_fraction * (length - 1))))
            prefix = engine.replay_prefix(problem["problem"], tensor["latent_embeddings"], position)
            original = tensor["latent_embeddings"][position].float()
            local_settings = replace(settings, max_latent_steps=max(1, settings.max_latent_steps - position))
            for method in ("B", "C"):
                for trial in range(trials):
                    key = (failure["trace_id"], method, position_fraction, trial)
                    if key in keys:
                        continue
                    seed = base_seed + failure_index * 100_000 + position * 1000 + (ord(method) - 65) * 100 + trial
                    if method == "B":
                        intervened = original
                    else:
                        LatentEngine.seed_all(seed)
                        sigma = float(e3["perturbation_scale"]) * float(torch.linalg.vector_norm(original)) / math.sqrt(original.numel())
                        intervened = original + sigma * torch.randn_like(original)
                    result = engine.continue_from_embedding(prefix, intervened, seed, local_settings, gold=problem["gold"])
                    append_jsonl(output_path, {
                        "stage": "E3", "model": model_key, "failure_trace": failure["trace_id"],
                        "source_trace": failure["trace_id"], "source_correct": False,
                        "problem_id": failure["problem_id"], "method": method,
                        "position": position_fraction, "position_index": position, "trial": trial,
                        "seed": seed, "correct": result.correct, "predicted_answer": result.predicted_answer,
                        "additional_forward_steps": result.forward_steps,
                        "prefix_recompute_steps": prefix.forward_steps,
                        "total_forward_steps": prefix.forward_steps + result.forward_steps,
                        "representation_change": float(torch.linalg.vector_norm(intervened - original).item()),
                    })
                    keys.add(key)
            for correct in correct_by_problem.get(failure["problem_id"], []):
                correct_tensor = torch.load(resolve_result_path(correct["tensor_path"], root), map_location="cpu", weights_only=False)
                if position >= len(correct_tensor["latent_embeddings"]):
                    continue
                shared = position == 0 or torch.allclose(
                    tensor["latent_embeddings"][:position], correct_tensor["latent_embeddings"][:position], atol=1e-5, rtol=1e-4
                )
                if not shared:
                    continue
                target = correct_tensor["latent_embeddings"][position].float()
                intervened = 0.5 * original + 0.5 * target
                for trial in range(trials):
                    key = (failure["trace_id"], "D", position_fraction, trial)
                    if key in keys:
                        continue
                    seed = base_seed + failure_index * 100_000 + position * 1000 + 400 + trial
                    result = engine.continue_from_embedding(prefix, intervened, seed, local_settings, gold=problem["gold"])
                    append_jsonl(output_path, {
                        "stage": "E3", "model": model_key, "failure_trace": failure["trace_id"],
                        "source_trace": failure["trace_id"], "source_correct": False,
                        "problem_id": failure["problem_id"], "method": "D",
                        "position": position_fraction, "position_index": position, "trial": trial,
                        "seed": seed, "correct": result.correct, "predicted_answer": result.predicted_answer,
                        "oracle_trace": correct["trace_id"], "additional_forward_steps": result.forward_steps,
                        "prefix_recompute_steps": prefix.forward_steps,
                        "total_forward_steps": prefix.forward_steps + result.forward_steps,
                        "representation_change": float(torch.linalg.vector_norm(intervened - original).item()),
                    })
                    keys.add(key)
                break
    controls = [
        row for row in rows if row.get("correct") is True and row.get("latent_steps", 0) > 0
    ][: int(e3.get("max_correct_controls_per_model", 4))]
    for control_index, control in enumerate(controls):
        tensor = torch.load(resolve_result_path(control["tensor_path"], root), map_location="cpu", weights_only=False)
        problem = problems[control["problem_id"]]
        length = len(tensor["latent_embeddings"])
        for position_fraction in [float(x) for x in e3["positions"]]:
            position = min(length - 1, int(round(position_fraction * (length - 1))))
            prefix = engine.replay_prefix(problem["problem"], tensor["latent_embeddings"], position)
            original = tensor["latent_embeddings"][position].float()
            local_settings = replace(settings, max_latent_steps=max(1, settings.max_latent_steps - position))
            for method in ("B", "C"):
                for trial in range(trials):
                    key = (control["trace_id"], method, position_fraction, trial)
                    if key in keys:
                        continue
                    seed = base_seed + 9_000_000 + control_index * 100_000 + position * 1000 + (ord(method) - 65) * 100 + trial
                    if method == "B":
                        intervened = original
                    else:
                        LatentEngine.seed_all(seed)
                        sigma = float(e3["perturbation_scale"]) * float(torch.linalg.vector_norm(original)) / math.sqrt(original.numel())
                        intervened = original + sigma * torch.randn_like(original)
                    result = engine.continue_from_embedding(prefix, intervened, seed, local_settings, gold=problem["gold"])
                    append_jsonl(output_path, {
                        "stage": "E3", "model": model_key, "failure_trace": control["trace_id"],
                        "source_trace": control["trace_id"], "source_correct": True,
                        "problem_id": control["problem_id"], "method": method,
                        "position": position_fraction, "position_index": position, "trial": trial,
                        "seed": seed, "correct": result.correct, "predicted_answer": result.predicted_answer,
                        "additional_forward_steps": result.forward_steps,
                        "prefix_recompute_steps": prefix.forward_steps,
                        "total_forward_steps": prefix.forward_steps + result.forward_steps,
                        "representation_change": float(torch.linalg.vector_norm(intervened - original).item()),
                        "control_preserved": result.correct,
                    })
                    keys.add(key)
    if not failures and not output_path.exists():
        append_jsonl(output_path, {"stage": "E3", "model": model_key, "status": "no-failed-trajectory"})
    return output_path

