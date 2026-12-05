from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from .data import Problem, extract_answer, has_boxed_answer, is_correct, load_jsonl
from .engine import GenerationSettings, LatentEngine, PrefixState, Trace
from .experiments import append_jsonl, read_result_rows
from .result_paths import record_result_path, resolve_result_path


def settings_from_v1(config: dict[str, Any], model_key: str, protocol: str = "official") -> GenerationSettings:
    generation = config["generation"]
    if protocol not in {"official", "unified_topk"}:
        raise ValueError(f"Unknown V1 protocol: {protocol}")
    noise_mode = "sft_topk" if protocol == "unified_topk" else (
        "grpo_nucleus" if model_key == "latent_grpo" else "sft_topk"
    )
    return GenerationSettings(
        max_latent_steps=int(generation["max_latent_steps"]),
        max_explicit_tokens=int(generation["max_explicit_tokens"]),
        top_k=int(generation["top_k"]),
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
        # Both official low-task evaluation CLIs disable latent Gumbel by
        # default. The unified protocol deliberately enables the same Top-K
        # implementation for both checkpoints.
        add_gumbel_noise=protocol == "unified_topk",
        gumbel_temperature=float(generation["gumbel_temperature"]),
        noise_scale=float(generation["noise_scale"]),
        use_one_sided_gumbel=bool(generation["use_one_sided_gumbel"]),
        noise_mode=noise_mode,
    )


def _cache_length(cache: Any) -> int:
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    legacy = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
    return int(legacy[0][0].shape[-2])


def entropy_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> float:
    scaled = logits.float() / temperature
    log_probs = torch.log_softmax(scaled, dim=-1)
    probs = log_probs.exp()
    return float((-(probs * log_probs).sum(dim=-1)).item())


def js_from_probs(previous: torch.Tensor, current: torch.Tensor) -> float:
    previous = previous.float().clamp_min(1e-30)
    current = current.float().clamp_min(1e-30)
    midpoint = 0.5 * (previous + current)
    js = 0.5 * (
        (previous * (previous.log() - midpoint.log())).sum()
        + (current * (current.log() - midpoint.log())).sum()
    )
    return float(js.item())


def first_consecutive_trigger(
    steps: list[dict[str, Any]],
    *,
    entropy_key: str,
    entropy_threshold: float,
    consecutive_steps: int,
    cosine_threshold: float | None = None,
) -> int | None:
    count = 0
    for step in steps:
        qualifies = float(step[entropy_key]) < entropy_threshold
        if cosine_threshold is not None:
            cosine = step.get("hidden_cosine")
            qualifies = qualifies and cosine is not None and float(cosine) > cosine_threshold
        count = count + 1 if qualifies else 0
        if count >= consecutive_steps:
            return int(step["step"])
    return None


def periodicity_metrics(vectors: torch.Tensor, top1_ids: list[int], max_lag: int) -> list[dict[str, Any]]:
    vectors = vectors.float()
    rows: list[dict[str, Any]] = []
    for lag in range(1, min(max_lag, len(vectors) - 1) + 1):
        cosine = F.cosine_similarity(vectors[:-lag], vectors[lag:], dim=-1)
        l2 = torch.linalg.vector_norm(vectors[:-lag] - vectors[lag:], dim=-1)
        ids_a = np.asarray(top1_ids[:-lag])
        ids_b = np.asarray(top1_ids[lag:])
        suffix = min(32, len(ids_a))
        rows.append(
            {
                "lag": lag,
                "cosine_mean": float(cosine.mean().item()),
                "cosine_last32_mean": float(cosine[-suffix:].mean().item()),
                "l2_mean": float(l2.mean().item()),
                "top1_agreement": float((ids_a == ids_b).mean()),
                "top1_last32_agreement": float((ids_a[-suffix:] == ids_b[-suffix:]).mean()),
            }
        )
    return rows


def diagnose_existing_trace(
    engine: LatentEngine,
    problem: str,
    gold: str,
    source_row: dict[str, Any],
    source_tensor: dict[str, Any],
    stall_config: dict[str, Any],
) -> dict[str, Any]:
    settings = GenerationSettings(**source_row["settings"])
    engine.seed_all(int(source_row["seed"]))
    prompt_ids = engine.build_prompt(problem)
    steps: list[dict[str, Any]] = []
    replay_embeddings: list[torch.Tensor] = []
    previous_probs: torch.Tensor | None = None
    previous_hidden: torch.Tensor | None = None
    previous_embedding: torch.Tensor | None = None
    trace = Trace(seed=int(source_row["seed"]), settings=settings)
    started = time.perf_counter()
    with torch.inference_mode():
        hidden, logits, cache, _ = engine._forward(
            input_ids=prompt_ids,
            attention_length=prompt_ids.shape[1],
        )
        trace.forward_steps = 1
        attention_length = int(prompt_ids.shape[1])
        for step_index in range(settings.max_latent_steps):
            logits_f32 = logits.float()
            probs = torch.softmax(logits_f32, dim=-1).squeeze(0)
            top1_id = int(logits_f32.argmax(dim=-1).item())
            top1_probability = float(probs[top1_id].item())
            end_probability = float(probs[engine.end_think_id].item())
            end_logit = logits_f32[0, engine.end_think_id]
            end_rank = int((logits_f32[0] > end_logit).sum().item()) + 1
            hidden_flat = hidden.squeeze(0).detach().float()
            hidden_l2 = None if previous_hidden is None else float(
                torch.linalg.vector_norm(hidden_flat - previous_hidden).item()
            )
            hidden_relative_l2 = None if previous_hidden is None else hidden_l2 / max(
                1e-12, float(torch.linalg.vector_norm(previous_hidden).item())
            )
            hidden_cosine = None if previous_hidden is None else float(
                F.cosine_similarity(hidden_flat, previous_hidden, dim=0).item()
            )
            record: dict[str, Any] = {
                "step": step_index,
                "position_id": attention_length - 1,
                "kv_cache_length": _cache_length(cache),
                "top1_id": top1_id,
                "top1_text": engine.tokenizer.decode([top1_id], skip_special_tokens=False),
                "top1_probability": top1_probability,
                "entropy_raw": entropy_from_logits(logits_f32),
                "entropy_temperature_0_6": entropy_from_logits(
                    logits_f32,
                    float(stall_config["soft_thinking_entropy_temperature"]),
                ),
                "js_from_previous_raw": (
                    None if previous_probs is None else js_from_probs(previous_probs, probs)
                ),
                "hidden_norm": float(torch.linalg.vector_norm(hidden_flat).item()),
                "hidden_l2": hidden_l2,
                "hidden_relative_l2": hidden_relative_l2,
                "hidden_cosine": hidden_cosine,
                "end_token_probability": end_probability,
                "end_token_rank": end_rank,
                "argmax_is_end": top1_id == engine.end_think_id,
            }
            if top1_id == engine.end_think_id:
                steps.append(record)
                trace.stopped_on_end = True
                break
            embedding, chosen_ids, chosen_weights, original_ids, original_weights = engine._latent_embedding(
                logits, settings
            )
            embedding_flat = embedding.squeeze(0).detach().float()
            embedding_l2 = None if previous_embedding is None else float(
                torch.linalg.vector_norm(embedding_flat - previous_embedding).item()
            )
            embedding_relative_l2 = None if previous_embedding is None else embedding_l2 / max(
                1e-12, float(torch.linalg.vector_norm(previous_embedding).item())
            )
            record.update(
                {
                    "embedding_norm": float(torch.linalg.vector_norm(embedding_flat).item()),
                    "embedding_l2": embedding_l2,
                    "embedding_relative_l2": embedding_relative_l2,
                    "pre_gumbel_topk_ids": original_ids.squeeze(0).cpu().tolist(),
                    "pre_gumbel_topk_weights": original_weights.squeeze(0).float().cpu().tolist(),
                    "post_gumbel_topk_ids": chosen_ids.squeeze(0).cpu().tolist(),
                    "post_gumbel_topk_weights": chosen_weights.squeeze(0).float().cpu().tolist(),
                }
            )
            steps.append(record)
            replay_embeddings.append(embedding_flat.cpu().bfloat16())
            previous_probs = probs.detach()
            previous_hidden = hidden_flat.detach()
            previous_embedding = embedding_flat.detach()
            hidden, logits, cache, _ = engine._forward(
                inputs_embeds=embedding.unsqueeze(1),
                cache=cache,
                attention_length=attention_length + 1,
            )
            trace.forward_steps += 1
            attention_length += 1
        else:
            trace.truncated_latent = True
        engine._finish_explicit(trace, cache, attention_length, logits, settings)
    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)
    trace.elapsed_seconds = time.perf_counter() - started
    trace.predicted_answer = extract_answer(trace.explicit_text)
    trace.format_error = not has_boxed_answer(trace.explicit_text)
    trace.correct = is_correct(trace.predicted_answer, gold)
    replayed = torch.stack(replay_embeddings) if replay_embeddings else torch.empty((0, 0), dtype=torch.bfloat16)
    expected = source_tensor["latent_embeddings"].bfloat16()
    latent_exact = replayed.shape == expected.shape and torch.equal(replayed, expected)
    explicit_exact = trace.explicit_ids == source_tensor["explicit_ids"].tolist()
    raw_trigger = first_consecutive_trigger(
        steps,
        entropy_key="entropy_raw",
        entropy_threshold=float(stall_config["entropy_threshold"]),
        consecutive_steps=int(stall_config["consecutive_steps"]),
    )
    soft_trigger = first_consecutive_trigger(
        steps,
        entropy_key="entropy_temperature_0_6",
        entropy_threshold=float(stall_config["entropy_threshold"]),
        consecutive_steps=int(stall_config["consecutive_steps"]),
    )
    joint_trigger = first_consecutive_trigger(
        steps,
        entropy_key="entropy_raw",
        entropy_threshold=float(stall_config["entropy_threshold"]),
        consecutive_steps=int(stall_config["consecutive_steps"]),
        cosine_threshold=float(stall_config["hidden_cosine_threshold"]),
    )
    return {
        "stage": "V1-E0",
        "model": source_row["model"],
        "source_trace": source_row["trace_id"],
        "problem_id": source_row["problem_id"],
        "dataset": source_row["dataset"],
        "seed": source_row["seed"],
        "gold": gold,
        "source_answer": source_row["predicted_answer"],
        "replayed_answer": trace.predicted_answer,
        "source_correct": source_row["correct"],
        "replayed_correct": trace.correct,
        "latent_exact": latent_exact,
        "explicit_exact": explicit_exact,
        "full_exact": latent_exact and explicit_exact,
        "latent_steps": len(replay_embeddings),
        "raw_entropy_trigger": raw_trigger,
        "soft_thinking_entropy_trigger": soft_trigger,
        "joint_trigger": joint_trigger,
        "paper_default_k_would_trigger": (
            len(steps) >= int(stall_config["paper_default_consecutive_steps"])
        ),
        "termination_logic": "argmax(next_token_logits) == first_token(</think>)",
        "steps": steps,
        "hidden_periodicity": periodicity_metrics(
            source_tensor["hidden_last"],
            [int(step["top1_id"]) for step in steps[: len(source_tensor["hidden_last"])]],
            int(stall_config["periodicity_max_lag"]),
        ),
        "embedding_periodicity": periodicity_metrics(
            source_tensor["latent_embeddings"],
            [int(step["top1_id"]) for step in steps[: len(source_tensor["latent_embeddings"])]],
            int(stall_config["periodicity_max_lag"]),
        ),
        "elapsed_seconds": trace.elapsed_seconds,
    }


def continue_discrete_reasoning(
    engine: LatentEngine,
    prefix: PrefixState,
    seed: int,
    settings: GenerationSettings,
    max_reasoning_tokens: int,
    gold: str,
) -> dict[str, Any]:
    engine.seed_all(seed)
    cache = copy.deepcopy(prefix.cache)
    logits = prefix.logits.clone()
    attention_length = prefix.attention_length
    reasoning_ids: list[int] = []
    forward_steps = 0
    started = time.perf_counter()
    stopped_on_end = False
    trace = Trace(seed=seed, settings=settings)
    with torch.inference_mode():
        for _ in range(max_reasoning_tokens):
            token_id = engine._sample_token(logits, settings.temperature, settings.top_p)
            if token_id == engine.end_think_id:
                stopped_on_end = True
                break
            reasoning_ids.append(token_id)
            token = torch.tensor([[token_id]], dtype=torch.long, device=engine.device)
            _, logits, cache, _ = engine._forward(
                input_ids=token,
                cache=cache,
                attention_length=attention_length + 1,
            )
            attention_length += 1
            forward_steps += 1
        engine._finish_explicit(trace, cache, attention_length, logits, settings)
    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)
    elapsed = time.perf_counter() - started
    predicted = extract_answer(trace.explicit_text)
    return {
        "reasoning_ids": reasoning_ids,
        "reasoning_text": engine.tokenizer.decode(reasoning_ids, skip_special_tokens=False),
        "stopped_on_end": stopped_on_end,
        "truncated_discrete_reasoning": len(reasoning_ids) >= max_reasoning_tokens,
        "explicit_ids": trace.explicit_ids,
        "explicit_text": trace.explicit_text,
        "predicted_answer": predicted,
        "correct": is_correct(predicted, gold),
        "format_error": not has_boxed_answer(trace.explicit_text),
        "continuation_forward_steps": forward_steps + trace.forward_steps,
        "elapsed_seconds": elapsed,
    }


def v0_truncated_grpo_rows(root: Path) -> list[dict[str, Any]]:
    rows = read_result_rows(root / "results" / "trajectories" / "latent_grpo.jsonl")
    return [row for row in rows if row.get("truncated_latent") is True]


def problem_map(root: Path) -> dict[str, dict[str, Any]]:
    return {
        row["problem_id"]: row
        for row in read_result_rows(root / "results" / "split.jsonl")
    }


def run_v1_e0(engine: LatentEngine, config: dict[str, Any], root: Path) -> Path:
    output = root / "results" / "v1" / "diagnostics" / "grpo.jsonl"
    completed = {row["source_trace"] for row in read_result_rows(output)}
    problems = problem_map(root)
    for source in v0_truncated_grpo_rows(root):
        if source["trace_id"] in completed:
            continue
        tensor = torch.load(resolve_result_path(source["tensor_path"], root), map_location="cpu", weights_only=False)
        problem = problems[source["problem_id"]]
        row = diagnose_existing_trace(
            engine,
            problem["problem"],
            problem["gold"],
            source,
            tensor,
            config["stall"],
        )
        append_jsonl(output, row)
        completed.add(source["trace_id"])
    return output


def _trace_summary(trace: Trace) -> dict[str, Any]:
    return {
        "predicted_answer": trace.predicted_answer,
        "correct": trace.correct,
        "explicit_text": trace.explicit_text,
        "explicit_tokens": len(trace.explicit_ids),
        "latent_steps_after_intervention": len(trace.latent_embeddings),
        "continuation_forward_steps": trace.forward_steps,
        "elapsed_seconds": trace.elapsed_seconds,
        "format_error": trace.format_error,
        "truncated_latent": trace.truncated_latent,
        "truncated_explicit": trace.truncated_explicit,
    }


def run_v1_e1(engine: LatentEngine, config: dict[str, Any], root: Path) -> Path:
    diagnostics_path = root / "results" / "v1" / "diagnostics" / "grpo.jsonl"
    diagnostics = read_result_rows(diagnostics_path)
    if len(diagnostics) != 8 or not all(row.get("full_exact") for row in diagnostics):
        raise RuntimeError("V1-E1 requires 8/8 exact E0 diagnostic replays")
    output = root / "results" / "v1" / "cold_stop" / "grpo.jsonl"
    existing = {
        (row["source_trace"], row["method"], row.get("position"), row["trial"])
        for row in read_result_rows(output)
    }
    sources = {
        row["trace_id"]: row
        for row in v0_truncated_grpo_rows(root)
    }
    problems = problem_map(root)
    settings = settings_from_v1(config, "latent_grpo", "official")
    trials = int(config["e1"]["trials_per_state"])
    base_seed = int(config["project"]["seed"]) + 1_000_000
    for source_index, diagnostic in enumerate(diagnostics):
        source = sources[diagnostic["source_trace"]]
        tensor = torch.load(resolve_result_path(source["tensor_path"], root), map_location="cpu", weights_only=False)
        problem = problems[source["problem_id"]]
        joint = diagnostic.get("joint_trigger")
        soft = diagnostic.get("soft_thinking_entropy_trigger")
        if joint is None or soft is None:
            continue
        jobs: list[tuple[str, int]] = [("A_continue", int(joint)), ("B_cold_stop_t06", int(soft)), ("C_joint_stop", int(joint))]
        jobs.extend(
            (f"D_force_{offset:+d}", max(0, min(len(tensor["latent_embeddings"]) - 1, int(joint) + int(offset))))
            for offset in config["e1"]["relative_force_offsets"]
        )
        for method, position in jobs:
            prefix = engine.replay_prefix(problem["problem"], tensor["latent_embeddings"], position)
            for trial in range(trials):
                key = (source["trace_id"], method, position, trial)
                if key in existing:
                    continue
                seed = base_seed + source_index * 10_000 + trial
                if method == "A_continue":
                    local_settings = replace(
                        settings,
                        max_latent_steps=max(1, settings.max_latent_steps - position),
                    )
                    result = engine.continue_from_embedding(
                        prefix,
                        tensor["latent_embeddings"][position],
                        seed,
                        local_settings,
                        gold=problem["gold"],
                    )
                else:
                    result = engine.force_end_from_prefix(
                        prefix,
                        seed,
                        settings,
                        gold=problem["gold"],
                    )
                row = {
                    "stage": "V1-E1",
                    "model": "latent_grpo",
                    "source_trace": source["trace_id"],
                    "problem_id": source["problem_id"],
                    "gold": problem["gold"],
                    "method": method,
                    "position": position,
                    "joint_trigger": joint,
                    "soft_thinking_entropy_trigger": soft,
                    "trial": trial,
                    "seed": seed,
                    "prefix_forward_steps": prefix.forward_steps,
                }
                row.update(_trace_summary(result))
                row["total_forward_steps"] = prefix.forward_steps + result.forward_steps
                append_jsonl(output, row)
                existing.add(key)
        if source_index < int(config["e1"]["discrete_smoke_traces"]):
            position = int(joint)
            prefix = engine.replay_prefix(problem["problem"], tensor["latent_embeddings"], position)
            method = "E_discrete_smoke"
            for trial in range(trials):
                key = (source["trace_id"], method, position, trial)
                if key in existing:
                    continue
                seed = base_seed + source_index * 10_000 + trial
                discrete = continue_discrete_reasoning(
                    engine,
                    prefix,
                    seed,
                    settings,
                    int(config["e1"]["max_discrete_reasoning_tokens"]),
                    problem["gold"],
                )
                row = {
                    "stage": "V1-E1",
                    "model": "latent_grpo",
                    "source_trace": source["trace_id"],
                    "problem_id": source["problem_id"],
                    "gold": problem["gold"],
                    "method": method,
                    "position": position,
                    "joint_trigger": joint,
                    "soft_thinking_entropy_trigger": soft,
                    "trial": trial,
                    "seed": seed,
                    "prefix_forward_steps": prefix.forward_steps,
                }
                row.update(discrete)
                row["total_forward_steps"] = prefix.forward_steps + discrete["continuation_forward_steps"]
                append_jsonl(output, row)
                existing.add(key)
    return output


_V1_DATA_FILES = {
    "gsm8k_aug": "GSM8k-Aug-test.jsonl",
    "gsm8k_hard": "GSM8k-Hard-test.jsonl",
    "svamp": "Svamp-test.jsonl",
    "multiarith": "Multiarith-test.jsonl",
}


def make_v1_expanded_split(config: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    """Create the frozen 40-hard + low-difficulty control split without V0 overlap."""
    output = root / "results" / "v1" / "expanded" / "split.jsonl"
    seed = int(config["project"]["seed"])
    used = {
        (row["dataset"], int(row["source_index"]))
        for row in read_result_rows(root / "results" / "split.jsonl")
    }
    selected: list[dict[str, Any]] = []
    for dataset_index, (dataset, filename) in enumerate(_V1_DATA_FILES.items()):
        if dataset == "gsm8k_hard":
            count = int(config["e2"]["gsm8k_hard_new_questions"])
        else:
            count = int(config["e2"]["controls_per_dataset"])
        source = load_jsonl(root / "data" / filename)
        candidates = [
            index for index in range(len(source)) if (dataset, index) not in used
        ]
        rng = random.Random(seed + 200_003 * (dataset_index + 1))
        indices = rng.sample(candidates, count)
        if dataset == "gsm8k_hard":
            heldout = set(indices[-int(config["e2"]["heldout_questions"]):])
        else:
            heldout = set()
        for source_index in indices:
            item = source[source_index]
            selected.append(
                {
                    "problem_id": f"{dataset}:{source_index}",
                    "dataset": dataset,
                    "source_index": source_index,
                    "problem": str(item["problem"]),
                    "gold": str(item["answer"]),
                    "split_role": (
                        "heldout" if source_index in heldout else
                        "development" if dataset == "gsm8k_hard" else
                        "control"
                    ),
                }
            )
    expected = selected
    if output.exists():
        existing = read_result_rows(output)
        if existing != expected:
            raise ValueError(f"Existing V1 split differs from frozen config: {output}")
        return existing
    for row in selected:
        append_jsonl(output, row)
    return selected


def _trace_trigger(trace: Trace, entropy: list[float], config: dict[str, Any]) -> int | None:
    steps = [
        {"step": index, "entropy": value, "hidden_cosine": trace.hidden_cosines[index]}
        for index, value in enumerate(entropy)
    ]
    return first_consecutive_trigger(
        steps,
        entropy_key="entropy",
        entropy_threshold=float(config["stall"]["entropy_threshold"]),
        consecutive_steps=int(config["stall"]["consecutive_steps"]),
        cosine_threshold=float(config["stall"]["hidden_cosine_threshold"]),
    )


def run_v1_e2(
    engine: LatentEngine,
    config: dict[str, Any],
    root: Path,
    model_key: str,
    protocol: str,
    *,
    smoke: bool = False,
) -> Path:
    """Run resumable expanded sampling; save tensors only for diagnostic representatives."""
    split = make_v1_expanded_split(config, root)
    if smoke:
        split = [next(row for row in split if row["split_role"] == "development")]
    suffix = "__smoke" if smoke else ""
    output = root / "results" / "v1" / "expanded" / f"{model_key}__{protocol}{suffix}.jsonl"
    existing_rows = read_result_rows(output)
    completed = {
        (row["problem_id"], int(row["path_index"]), int(row["seed"]))
        for row in existing_rows
    }
    representative_counts = {
        "normal_correct": sum(row.get("tensor_role") == "normal_correct" for row in existing_rows),
        "ordinary_error": sum(row.get("tensor_role") == "ordinary_error" for row in existing_rows),
    }
    settings = settings_from_v1(config, model_key, protocol)
    samples = 2 if smoke else int(config["e2"]["samples_per_question"])
    base_seed = int(config["project"]["seed"]) + 20_000_000
    for problem_index, problem in enumerate(split):
        for path_index in range(samples):
            seed = base_seed + problem_index * 100_000 + path_index
            key = (problem["problem_id"], path_index, seed)
            if key in completed:
                continue
            trace = engine.generate(
                problem["problem"], seed, settings, gold=problem["gold"]
            )
            joint_trigger = _trace_trigger(trace, trace.entropies, config)
            soft_joint_trigger = _trace_trigger(
                trace, trace.entropies_temperature_0_6, config
            )
            tensor_role: str | None = None
            if joint_trigger is not None:
                tensor_role = "stalled"
            elif trace.correct and representative_counts["normal_correct"] < int(config["e3"]["representative_normal_correct"]):
                tensor_role = "normal_correct"
            elif (not trace.correct) and representative_counts["ordinary_error"] < int(config["e3"]["representative_ordinary_error"]):
                tensor_role = "ordinary_error"
            tensor_path = None
            if tensor_role is not None:
                tensor_dir = root / "results" / "v1" / "expanded" / "tensors" / model_key / protocol
                tensor_dir.mkdir(parents=True, exist_ok=True)
                safe_id = problem["problem_id"].replace(":", "-")
                path = tensor_dir / f"{safe_id}__path{path_index}__seed{seed}{suffix}.pt"
                torch.save(trace.tensors(), path)
                tensor_path = record_result_path(path, root)
                if tensor_role in representative_counts:
                    representative_counts[tensor_role] += 1
            row = {
                "stage": "V1-E2-smoke" if smoke else "V1-E2",
                "model": model_key,
                "protocol": protocol,
                "problem_id": problem["problem_id"],
                "dataset": problem["dataset"],
                "source_index": problem["source_index"],
                "split_role": problem["split_role"],
                "gold": problem["gold"],
                "path_index": path_index,
                "seed": seed,
                "joint_stall_trigger": joint_trigger,
                "temperature_0_6_joint_stall_trigger": soft_joint_trigger,
                "stall_false_positive": joint_trigger is not None and bool(trace.correct),
                "tensor_role": tensor_role,
                "tensor_path": tensor_path,
            }
            row.update(trace.summary())
            append_jsonl(output, row)
            completed.add(key)
    return output


def _select_layerwise_candidates(
    rows: list[dict[str, Any]], e3_config: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    eligible = [
        row
        for row in rows
        if row.get("split_role") == "development" and int(row.get("latent_steps", 0)) > 0
    ]
    selected: list[tuple[str, dict[str, Any]]] = []
    specifications = (
        (
            "normal_correct",
            int(e3_config["representative_normal_correct"]),
            lambda row: row.get("joint_stall_trigger") is None
            and bool(row.get("correct"))
            and bool(row.get("stopped_on_end"))
            and not bool(row.get("truncated_explicit")),
        ),
        (
            "ordinary_error",
            int(e3_config["representative_ordinary_error"]),
            lambda row: row.get("joint_stall_trigger") is None
            and not bool(row.get("correct"))
            and bool(row.get("stopped_on_end"))
            and not bool(row.get("truncated_explicit")),
        ),
        (
            "stalled",
            int(e3_config["max_stalled_questions"]),
            lambda row: row.get("joint_stall_trigger") is not None,
        ),
    )
    for category, limit, predicate in specifications:
        seen_problems: set[str] = set()
        for row in sorted(eligible, key=lambda item: (item["problem_id"], item["path_index"])):
            if len(seen_problems) >= limit:
                break
            if row["problem_id"] in seen_problems or not predicate(row):
                continue
            selected.append((category, row))
            seen_problems.add(row["problem_id"])
    return selected


def _layerwise_target_positions(
    category: str,
    latent_steps: int,
    trigger: int | None,
    normalized_positions: list[float],
) -> list[tuple[str, int]]:
    if latent_steps <= 0:
        return []
    if category == "stalled":
        if trigger is None:
            raise ValueError("A stalled candidate requires a trigger position")
        proposed = [
            ("pre_stall_minus4", trigger - 4),
            ("stall_entry", trigger),
            ("stall_plus4", trigger + 4),
            ("stall_plus16", trigger + 16),
        ]
    else:
        proposed = [
            (f"progress_{fraction:.2f}", int(round((latent_steps - 1) * fraction)))
            for fraction in normalized_positions
        ]
    seen: set[int] = set()
    output: list[tuple[str, int]] = []
    for label, position in proposed:
        clipped = max(0, min(latent_steps - 1, int(position)))
        if clipped not in seen:
            output.append((label, clipped))
            seen.add(clipped)
    return output


def _layerwise_metrics(
    engine: LatentEngine,
    layers: torch.Tensor,
    previous_layers: torch.Tensor | None,
    top_k: int,
) -> list[dict[str, Any]]:
    # HF hidden_states contains the embedding input plus one state per decoder
    # layer. The final entry is already passed through the final RMSNorm.
    raw_layers = layers[1:].float()
    previous_raw = None if previous_layers is None else previous_layers[1:].float()
    distributions: list[torch.Tensor] = []
    logits_per_layer: list[torch.Tensor] = []
    with torch.inference_mode():
        for layer_index, raw in enumerate(raw_layers):
            vector = raw.to(engine.device, dtype=engine.dtype)
            if layer_index < len(raw_layers) - 1:
                vector = engine.model.model.norm(vector)
            logits = engine.model.lm_head(vector).float()
            logits_per_layer.append(logits)
            distributions.append(torch.softmax(logits, dim=-1))
    final_probs = distributions[-1]
    final_topk = torch.topk(final_probs, top_k).indices
    final_set = set(final_topk.cpu().tolist())
    metrics: list[dict[str, Any]] = []
    for layer_index, (logits, probs) in enumerate(zip(logits_per_layer, distributions), start=1):
        top1_id = int(logits.argmax().item())
        layer_topk = torch.topk(probs, top_k).indices.cpu().tolist()
        adjacent_cosine = None
        if previous_raw is not None:
            adjacent_cosine = float(
                F.cosine_similarity(
                    raw_layers[layer_index - 1], previous_raw[layer_index - 1], dim=0
                ).item()
            )
        metrics.append(
            {
                "layer": layer_index,
                "entropy": entropy_from_logits(logits),
                "top1_probability": float(probs[top1_id].item()),
                "top1_id": top1_id,
                "top1_text": engine.tokenizer.decode([top1_id], skip_special_tokens=False),
                "final_topk_overlap": len(final_set.intersection(layer_topk)) / top_k,
                "js_to_final": js_from_probs(probs, final_probs),
                "adjacent_hidden_cosine": adjacent_cosine,
                "topk_ids": layer_topk,
            }
        )
    return metrics


def run_v1_e3(
    engine: LatentEngine,
    config: dict[str, Any],
    root: Path,
    model_key: str,
    protocol: str,
    *,
    shard_index: int,
    num_shards: int,
) -> Path:
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard {shard_index}/{num_shards}")
    source_path = root / "results" / "v1" / "expanded" / f"{model_key}__{protocol}.jsonl"
    source_rows = read_result_rows(source_path)
    expected = 52 * int(config["e2"]["samples_per_question"])
    if len(source_rows) != expected:
        raise RuntimeError(f"E3 requires complete E2 source: {source_path} has {len(source_rows)}/{expected}")
    candidates = _select_layerwise_candidates(source_rows, config["e3"])
    candidates = [item for index, item in enumerate(candidates) if index % num_shards == shard_index]
    problems = {
        row["problem_id"]: row
        for row in read_result_rows(root / "results" / "v1" / "expanded" / "split.jsonl")
    }
    output = root / "results" / "v1" / "layerwise" / f"{model_key}__{protocol}__shard{shard_index}.jsonl"
    completed = {
        (row["problem_id"], int(row["path_index"]), int(row["position"]))
        for row in read_result_rows(output)
    }
    for category, source in candidates:
        planned_targets = _layerwise_target_positions(
            category,
            int(source["latent_steps"]),
            source.get("joint_stall_trigger"),
            [float(value) for value in config["e3"]["normalized_positions"]],
        )
        if all(
            (source["problem_id"], int(source["path_index"]), position) in completed
            for _, position in planned_targets
        ):
            continue
        problem = problems[source["problem_id"]]
        settings = GenerationSettings(**source["settings"])
        trace = engine.generate(
            problem["problem"],
            int(source["seed"]),
            settings,
            gold=problem["gold"],
            capture_layers=True,
        )
        text_exact = trace.explicit_text == source["final_text"]
        length_exact = len(trace.latent_embeddings) == int(source["latent_steps"])
        embedding_exact: bool | None = None
        if source.get("tensor_path"):
            saved = torch.load(resolve_result_path(source["tensor_path"], root), map_location="cpu", weights_only=False)
            replayed = torch.stack(trace.latent_embeddings).bfloat16()
            embedding_exact = replayed.shape == saved["latent_embeddings"].shape and torch.equal(
                replayed, saved["latent_embeddings"].bfloat16()
            )
        replay_exact = text_exact and length_exact and embedding_exact is not False
        if not replay_exact:
            raise RuntimeError(
                f"Layerwise replay mismatch for {model_key}/{protocol}/{source['problem_id']}/path{source['path_index']}"
            )
        if len(trace.intermediate_hidden) != int(source["latent_steps"]):
            raise RuntimeError("Captured layer count does not match replayed latent length")
        for state_label, position in planned_targets:
            key = (source["problem_id"], int(source["path_index"]), position)
            if key in completed:
                continue
            previous = trace.intermediate_hidden[position - 1] if position > 0 else None
            metrics = _layerwise_metrics(
                engine,
                trace.intermediate_hidden[position],
                previous,
                int(config["e3"]["final_top_k_overlap"]),
            )
            append_jsonl(
                output,
                {
                    "stage": "V1-E3",
                    "model": model_key,
                    "protocol": protocol,
                    "shard_index": shard_index,
                    "num_shards": num_shards,
                    "category": category,
                    "state_label": state_label,
                    "problem_id": source["problem_id"],
                    "path_index": source["path_index"],
                    "seed": source["seed"],
                    "position": position,
                    "latent_steps": source["latent_steps"],
                    "joint_stall_trigger": source.get("joint_stall_trigger"),
                    "source_correct": source["correct"],
                    "text_exact": text_exact,
                    "length_exact": length_exact,
                    "embedding_exact": embedding_exact,
                    "replay_exact": replay_exact,
                    "layers": metrics,
                },
            )
            completed.add(key)
    return output


def _select_escape_candidates(
    rows: list[dict[str, Any]], e3_config: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    eligible = [
        row
        for row in rows
        if row.get("split_role") == "development" and int(row.get("latent_steps", 0)) > 0
    ]
    selected: list[tuple[str, dict[str, Any]]] = []
    specifications = (
        (
            "stalled",
            int(e3_config["max_stalled_questions"]),
            lambda row: row.get("joint_stall_trigger") is not None,
        ),
        (
            "correct_control",
            int(e3_config["representative_normal_correct"]),
            lambda row: row.get("joint_stall_trigger") is None
            and bool(row.get("correct"))
            and bool(row.get("stopped_on_end"))
            and not bool(row.get("truncated_explicit")),
        ),
    )
    for category, limit, predicate in specifications:
        seen: set[str] = set()
        for row in sorted(eligible, key=lambda item: (item["problem_id"], item["path_index"])):
            if len(seen) >= limit:
                break
            if row["problem_id"] in seen or not predicate(row):
                continue
            selected.append((category, row))
            seen.add(row["problem_id"])
    return selected


def _escape_outcomes(
    trace: Trace,
    source_top1: int,
    config: dict[str, Any],
    *,
    forced_end: bool,
) -> dict[str, Any]:
    post_trigger = _trace_trigger(trace, trace.entropies, config) if trace.entropies else None
    window = min(8, len(trace.latent_top1_ids))
    changed_token = any(token != source_top1 for token in trace.latent_top1_ids[:window])
    raised_entropy = any(
        entropy >= float(config["stall"]["entropy_threshold"])
        for entropy in trace.entropies[:window]
    )
    changed_direction = any(
        cosine is not None and cosine <= float(config["stall"]["hidden_cosine_threshold"])
        for cosine in trace.hidden_cosines[:window]
    )
    escaped = forced_end or changed_token or raised_entropy or changed_direction
    return {
        "escaped_near_repeat": escaped,
        "post_intervention_stall_trigger": post_trigger,
        "reentered_stall": escaped and post_trigger is not None,
        "normal_latent_end": forced_end or trace.stopped_on_end,
        "escape_window_steps": window,
        "escape_changed_top1": changed_token,
        "escape_raised_entropy": raised_entropy,
        "escape_changed_direction": changed_direction,
    }


def run_v1_e4(
    engine: LatentEngine,
    config: dict[str, Any],
    root: Path,
    protocol: str,
    *,
    shard_index: int,
    num_shards: int,
) -> Path:
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard {shard_index}/{num_shards}")
    model_key = "latent_grpo"
    source_path = root / "results" / "v1" / "expanded" / f"{model_key}__{protocol}.jsonl"
    source_rows = read_result_rows(source_path)
    expected = 52 * int(config["e2"]["samples_per_question"])
    if len(source_rows) != expected:
        raise RuntimeError(f"E4 requires complete E2 source: {len(source_rows)}/{expected}")
    candidates = _select_escape_candidates(source_rows, config["e3"])
    candidates = [item for index, item in enumerate(candidates) if index % num_shards == shard_index]
    problems = {
        row["problem_id"]: row
        for row in read_result_rows(root / "results" / "v1" / "expanded" / "split.jsonl")
    }
    output = root / "results" / "v1" / "escape" / f"{model_key}__{protocol}__shard{shard_index}.jsonl"
    completed = {
        (row["problem_id"], int(row["path_index"]), row["method"], int(row["trial"]))
        for row in read_result_rows(output)
    }
    trials = int(config["e4"]["trials_per_method"])
    base_seed = int(config["project"]["seed"]) + 40_000_000
    for candidate_index, (category, source) in enumerate(candidates):
        problem = problems[source["problem_id"]]
        settings = GenerationSettings(**source["settings"])
        source_trace = engine.generate(
            problem["problem"], int(source["seed"]), settings, gold=problem["gold"]
        )
        if (
            source_trace.explicit_text != source["final_text"]
            or len(source_trace.latent_embeddings) != int(source["latent_steps"])
        ):
            raise RuntimeError(f"E4 source replay mismatch: {source['problem_id']}")
        if category == "stalled":
            intervention_position = int(source["joint_stall_trigger"])
        else:
            intervention_position = int(round(0.75 * (len(source_trace.latent_embeddings) - 1)))
        intervention_position = max(0, min(len(source_trace.latent_embeddings) - 1, intervention_position))
        source_top1 = int(source["latent_top1_ids"][intervention_position])
        jobs: list[tuple[str, str, float | int | None]] = [
            ("A_continue", "source", None),
            ("B_gumbel_resample", "gumbel", None),
            ("G_cold_stop", "cold_stop", None),
        ]
        jobs.extend(
            (f"C_temperature_{temperature:g}", "temperature", float(temperature))
            for temperature in config["e4"]["latent_temperatures"]
        )
        jobs.extend(
            (f"D_perturb_{scale:g}", "perturb", float(scale))
            for scale in config["e4"]["embedding_perturbation_scales"]
        )
        jobs.extend(
            (f"E_rollback_{steps}", "rollback", int(steps))
            for steps in config["e4"]["rollback_steps"]
        )
        prefixes: dict[int, PrefixState] = {}
        for method, kind, value in jobs:
            position = (
                max(0, intervention_position - int(value))
                if kind == "rollback" else intervention_position
            )
            if position not in prefixes:
                prefixes[position] = engine.replay_prefix(
                    problem["problem"], source_trace.latent_embeddings, position
                )
            prefix = prefixes[position]
            for trial in range(trials):
                key = (source["problem_id"], int(source["path_index"]), method, trial)
                if key in completed:
                    continue
                seed = base_seed + shard_index * 1_000_000 + candidate_index * 10_000 + trial
                forced_end = kind == "cold_stop"
                local_settings = replace(
                    settings,
                    max_latent_steps=max(1, settings.max_latent_steps - position),
                )
                if forced_end:
                    result = engine.force_end_from_prefix(
                        prefix, seed, local_settings, gold=problem["gold"]
                    )
                else:
                    rng_state = None
                    if kind == "source":
                        embedding = source_trace.latent_embeddings[position]
                    elif kind in {"gumbel", "temperature", "rollback"}:
                        engine.seed_all(seed)
                        local_settings = replace(
                            local_settings,
                            add_gumbel_noise=True,
                            gumbel_temperature=(
                                float(value) if kind == "temperature" else settings.gumbel_temperature
                            ),
                        )
                        embedding, *_ = engine._latent_embedding(prefix.logits, local_settings)
                        rng_state = engine.capture_rng()
                    elif kind == "perturb":
                        engine.seed_all(seed)
                        base = source_trace.latent_embeddings[position].to(
                            engine.device, dtype=engine.dtype
                        )
                        noise = torch.randn_like(base)
                        noise = noise / noise.float().norm().clamp_min(1e-12)
                        embedding = base + noise * (float(value) * base.float().norm())
                        rng_state = engine.capture_rng()
                    else:
                        raise ValueError(f"Unknown E4 intervention kind: {kind}")
                    result = engine.continue_from_embedding(
                        prefix,
                        embedding,
                        seed,
                        local_settings,
                        gold=problem["gold"],
                        rng_state=rng_state,
                    )
                outcomes = _escape_outcomes(
                    result, source_top1, config, forced_end=forced_end
                )
                append_jsonl(
                    output,
                    {
                        "stage": "V1-E4",
                        "model": model_key,
                        "protocol": protocol,
                        "shard_index": shard_index,
                        "num_shards": num_shards,
                        "category": category,
                        "problem_id": source["problem_id"],
                        "path_index": source["path_index"],
                        "gold": problem["gold"],
                        "source_correct": source["correct"],
                        "method": method,
                        "intervention_kind": kind,
                        "intervention_value": value,
                        "source_trigger": source.get("joint_stall_trigger"),
                        "position": position,
                        "trial": trial,
                        "seed": seed,
                        "predicted_answer": result.predicted_answer,
                        "correct": result.correct,
                        "correct_control_destroyed": category == "correct_control" and not bool(result.correct),
                        "format_error": result.format_error,
                        "truncated_latent": result.truncated_latent,
                        "truncated_explicit": result.truncated_explicit,
                        "continuation_forward_steps": result.forward_steps,
                        "prefix_forward_steps": prefix.forward_steps,
                        "total_forward_steps": prefix.forward_steps + result.forward_steps,
                        "elapsed_seconds": result.elapsed_seconds,
                        "latent_steps_after_intervention": len(result.latent_embeddings),
                        **outcomes,
                    },
                )
                completed.add(key)
    return output
