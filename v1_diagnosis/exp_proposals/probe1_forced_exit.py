#!/usr/bin/env python3
"""Probe 1: Forced-Exit Trajectory Audit (V1 Diagnosis).

Measures along latent reasoning trajectories (every N steps, dense early):
1. "First-Right-Then-Wrong" (latent degradation / overthinking):
   final answer is wrong, yet forced exit at an earlier step t < T yields gold.
   Subdivided into:
   - step0_only_correct: only t=0 (before any latent step) was correct
   - latent_computed_then_degraded: some t >= 1 was correct (and tracked whether t=0 was already right or wrong)
2. "Truncated-but-Already-Correct" (termination failure):
   truncated at max_latent_steps=128 while forced-exit at T=128 (or late steps) is correct.
3. Answer emergence & stability curve for normal correct vs wrong vs stalled trajectories.

Shared-GPU discipline:
- Caps per-process CUDA memory to 25% via torch.cuda.set_per_process_memory_fraction(0.25, device=0)
- Runs strictly under torch.inference_mode(), detaching intermediates to CPU.
- Never uses heldout problems.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)

REPO_ROOT = Path("/nfs-data2/niuyizhuo/latent-sleep-exploration")
sys.path.insert(0, str(REPO_ROOT))

from latent_sleep.data import extract_answer, has_boxed_answer, is_correct
from latent_sleep.engine import GenerationSettings, LatentEngine
from latent_sleep.experiments import read_result_rows
from latent_sleep.result_paths import resolve_result_path


PROBE_GRID = [0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128]


def greedy_force_exit(
    engine: LatentEngine,
    cache: Any,
    attention_length: int,
    gold: str,
    max_explicit_tokens: int = 48,
) -> dict[str, Any]:
    """Deterministically append </think> and greedily decode the answer from current KV cache."""
    local_cache = copy.deepcopy(cache)
    end_ids = torch.tensor([engine.end_think_ids], dtype=torch.long, device=engine.device)
    attn_len = attention_length + len(engine.end_think_ids)
    with torch.inference_mode():
        _, logits, local_cache, _ = engine._forward(
            input_ids=end_ids,
            cache=local_cache,
            attention_length=attn_len,
        )
        explicit_ids: list[int] = []
        truncated = False
        for _ in range(max_explicit_tokens):
            token_id = int(logits.argmax(dim=-1).item())
            explicit_ids.append(token_id)
            if token_id in engine.eos_ids:
                break
            token = torch.tensor([[token_id]], dtype=torch.long, device=engine.device)
            attn_len += 1
            _, logits, local_cache, _ = engine._forward(
                input_ids=token,
                cache=local_cache,
                attention_length=attn_len,
            )
        else:
            truncated = True
    del local_cache
    text = engine.tokenizer.decode(explicit_ids, skip_special_tokens=False)
    pred = extract_answer(text)
    return {
        "predicted_answer": pred,
        "correct": bool(is_correct(pred, gold)),
        "format_error": not has_boxed_answer(text),
        "explicit_tokens": len(explicit_ids),
        "truncated_explicit": truncated,
        "explicit_text": text[:160],
    }


def probe_trajectory(
    engine: LatentEngine,
    problem: str,
    gold: str,
    source_row: dict[str, Any],
    saved_embeddings: torch.Tensor | None,
    grid: list[int],
) -> dict[str, Any]:
    """Single-pass replay of a trajectory with greedy forced-exit probes on `grid`."""
    settings = GenerationSettings(**source_row["settings"])
    engine.seed_all(int(source_row["seed"]))
    prompt_ids = engine.build_prompt(problem)
    grid_set = set(grid)
    checkpoints: list[dict[str, Any]] = []
    latent_steps_executed = 0
    stopped_on_end = False
    truncated_latent = False

    with torch.inference_mode():
        hidden, logits, cache, _ = engine._forward(
            input_ids=prompt_ids,
            attention_length=prompt_ids.shape[1],
        )
        attention_length = int(prompt_ids.shape[1])

        def record_probe(step_idx: int, cur_logits: torch.Tensor) -> None:
            logits_f32 = cur_logits.float()
            probs = torch.softmax(logits_f32, dim=-1).squeeze(0)
            end_prob = float(probs[engine.end_think_id].item())
            top1_id = int(logits_f32.argmax(dim=-1).item())
            ent = float(engine._entropy(logits_f32))
            res = greedy_force_exit(engine, cache, attention_length, gold)
            res.update(
                {
                    "step": step_idx,
                    "entropy_raw": ent,
                    "end_think_prob": end_prob,
                    "top1_id": top1_id,
                    "top1_text": engine.tokenizer.decode([top1_id], skip_special_tokens=False),
                }
            )
            checkpoints.append(res)

        # Step 0: right after prompt + <think>, before any soft token
        if 0 in grid_set:
            record_probe(0, logits)

        max_steps = (
            int(saved_embeddings.shape[0])
            if saved_embeddings is not None
            else settings.max_latent_steps
        )
        for step in range(max_steps):
            if saved_embeddings is None:
                if int(logits.argmax(dim=-1).item()) == engine.end_think_id:
                    stopped_on_end = True
                    break
                embedding, *_ = engine._latent_embedding(logits, settings)
                emb_input = embedding.unsqueeze(1)
            else:
                emb_input = saved_embeddings[step].to(
                    device=engine.device, dtype=engine.dtype
                ).view(1, 1, -1)

            hidden, logits, cache, _ = engine._forward(
                inputs_embeds=emb_input,
                cache=cache,
                attention_length=attention_length + 1,
            )
            attention_length += 1
            latent_steps_executed += 1

            if latent_steps_executed in grid_set:
                record_probe(latent_steps_executed, logits)
        else:
            if saved_embeddings is None:
                truncated_latent = True
            else:
                stopped_on_end = bool(source_row.get("stopped_on_end", False))
                truncated_latent = bool(source_row.get("truncated_latent", False))

        # Always probe the final latent state T if not already in grid
        if not checkpoints or checkpoints[-1]["step"] != latent_steps_executed:
            record_probe(latent_steps_executed, logits)

    del cache

    # Classify trajectory dynamics
    final_greedy_correct = checkpoints[-1]["correct"]
    source_correct = bool(source_row["correct"])
    correct_steps = [c["step"] for c in checkpoints if c["correct"]]
    latent_correct_steps = [c["step"] for c in checkpoints if c["correct"] and c["step"] >= 1]
    step0_correct = any(c["step"] == 0 and c["correct"] for c in checkpoints)
    first_correct_step = correct_steps[0] if correct_steps else None
    last_correct_step = correct_steps[-1] if correct_steps else None

    # Use greedy final answer to keep forced-exit decoding protocol strictly matched,
    # AND also track against source stochastic final correctness!
    if final_greedy_correct:
        if truncated_latent:
            category = "truncated_already_correct"
        else:
            category = "final_correct"
    else:
        if latent_correct_steps:
            category = (
                "truncated_first_right_then_wrong"
                if truncated_latent
                else "first_right_then_wrong_latent"
            )
        elif step0_correct:
            category = (
                "truncated_step0_only_correct"
                if truncated_latent
                else "first_right_then_wrong_step0_only"
            )
        else:
            category = "truncated_never_right" if truncated_latent else "never_right"

    # Also check strict transition: wrong -> right -> wrong (excluding step 0 luck)
    computed_then_lost = (not step0_correct) and bool(latent_correct_steps) and (not final_greedy_correct)

    return {
        "model": source_row["model"],
        "cohort": source_row["_cohort"],
        "protocol": source_row.get("protocol", "v0_e1"),
        "problem_id": source_row["problem_id"],
        "dataset": source_row["dataset"],
        "path_index": source_row.get("path_index"),
        "seed": int(source_row["seed"]),
        "gold": gold,
        "source_correct": source_correct,
        "source_predicted_answer": source_row.get("predicted_answer", ""),
        "source_latent_steps": int(source_row["latent_steps"]),
        "replayed_latent_steps": latent_steps_executed,
        "length_exact": latent_steps_executed == int(source_row["latent_steps"]),
        "truncated_latent": truncated_latent,
        "joint_stall_trigger": source_row.get("joint_stall_trigger"),
        "final_greedy_correct": final_greedy_correct,
        "step0_correct": step0_correct,
        "any_correct_step": bool(correct_steps),
        "any_latent_correct_step": bool(latent_correct_steps),
        "computed_then_lost": computed_then_lost,
        "num_correct_checkpoints": len(correct_steps),
        "first_correct_step": first_correct_step,
        "last_correct_step": last_correct_step,
        "category": category,
        "checkpoints": checkpoints,
    }


def build_cohorts(model_key: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Collect non-heldout unbiased censuses + targeted stall/truncated cohorts."""
    v0_problems = {
        r["problem_id"]: r for r in read_result_rows(REPO_ROOT / "results" / "split.jsonl")
    }
    v1_problems = {
        r["problem_id"]: r
        for r in read_result_rows(REPO_ROOT / "results" / "v1" / "expanded" / "split.jsonl")
        if r.get("split_role") != "heldout"
    }
    all_problems = {**v0_problems, **v1_problems}

    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()

    def add_row(row: dict[str, Any], cohort: str) -> None:
        key = (row["problem_id"], int(row["seed"]), cohort)
        if key in seen:
            return
        r = dict(row)
        r["_cohort"] = cohort
        selected.append(r)
        seen.add(key)

    # Cohort 1: Unbiased V0 50-problem census (path 0 of all 50 problems across 4 datasets)
    v0_rows = read_result_rows(REPO_ROOT / "results" / "trajectories" / f"{model_key}.jsonl")
    for r in v0_rows:
        if int(r["path_index"]) == 0:
            add_row(r, "v0_census_50")
    # Also all V0 truncated traces
    for r in v0_rows:
        if r.get("truncated_latent"):
            add_row(r, "v0_truncated")

    # Cohort 2: Unbiased V1-E2 GSM8K-Hard dev census (path 0 of all 30 dev problems, official)
    v1_off = read_result_rows(
        REPO_ROOT / "results" / "v1" / "expanded" / f"{model_key}__official.jsonl"
    )
    for r in v1_off:
        if r.get("split_role") == "development" and int(r["path_index"]) == 0:
            add_row(r, "v1_hard_dev_census_30")

    # Cohort 3: Targeted stalled traces from V1-E2 dev (GRPO unified_topk: 1 per unique stalled dev prob)
    if model_key == "latent_grpo":
        v1_uni = read_result_rows(
            REPO_ROOT / "results" / "v1" / "expanded" / f"{model_key}__unified_topk.jsonl"
        )
        seen_stalled_p: set[str] = set()
        for r in sorted(v1_uni, key=lambda x: (x["problem_id"], int(x["path_index"]))):
            if r.get("split_role") == "development" and r.get("joint_stall_trigger") is not None:
                if r["problem_id"] not in seen_stalled_p:
                    add_row(r, "v1_grpo_stalled_dev_unique")
                    seen_stalled_p.add(r["problem_id"])

    return selected, all_problems


def print_summary(rows: list[dict[str, Any]]) -> None:
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[(r["model"], r["cohort"])].append(r)

    print("\n" + "=" * 90)
    print("PROBE 1: FORCED-EXIT TRAJECTORY AUDIT SUMMARY")
    print("=" * 90)
    for (model, cohort), group in sorted(by_group.items()):
        n = len(group)
        cats = Counter(r["category"] for r in group)
        final_wrong = [r for r in group if not r["final_greedy_correct"]]
        n_wrong = len(final_wrong)
        frtw_latent = sum(
            r["category"] in {"first_right_then_wrong_latent", "truncated_first_right_then_wrong"}
            for r in group
        )
        frtw_step0 = sum(
            r["category"] in {"first_right_then_wrong_step0_only", "truncated_step0_only_correct"}
            for r in group
        )
        comp_lost = sum(r["computed_then_lost"] for r in group)
        trunc_rows = [r for r in group if r["truncated_latent"]]
        trunc_already = sum(r["category"] == "truncated_already_correct" for r in trunc_rows)
        trunc_frtw = sum(r["category"] == "truncated_first_right_then_wrong" for r in trunc_rows)
        len_ok = sum(r["length_exact"] for r in group)
        print(f"\n[{model} | {cohort}] n={n} (len_exact={len_ok}/{n})")
        print(f"  Final greedy correct: {n - n_wrong}/{n} ({100*(n-n_wrong)/max(1,n):.1f}%)")
        print(f"  Final greedy wrong:   {n_wrong}/{n}")
        if n_wrong:
            print(
                f"    - First-Right-Then-Wrong (any t>=1 correct): {frtw_latent}/{n_wrong} "
                f"({100*frtw_latent/n_wrong:.1f}% of wrong) | strict computed(t>=1, not t=0)->lost: {comp_lost}/{n_wrong} ({100*comp_lost/n_wrong:.1f}%)"
            )
            print(
                f"    - Step-0-only correct then lost:             {frtw_step0}/{n_wrong} "
                f"({100*frtw_step0/n_wrong:.1f}% of wrong)"
            )
        if trunc_rows:
            print(
                f"  Truncated (T=128): {len(trunc_rows)} | already_correct_at_128={trunc_already} | "
                f"right_earlier_t>=1={trunc_frtw}"
            )
        print(f"  Categories: {dict(cats)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["latent_grpo", "latent_sft"])
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "v1_diagnosis" / "exp_proposals" / "outputs" / "probe1_forced_exit.jsonl",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    model_dirs = {
        "latent_grpo": REPO_ROOT / "models" / "latent-grpo-top10",
        "latent_sft": REPO_ROOT / "models" / "latent-sft-top10",
    }

    all_results: list[dict[str, Any]] = []
    # Resume support
    done_keys: set[tuple[str, str, str, int]] = set()
    if args.out.exists():
        for row in read_result_rows(args.out):
            all_results.append(row)
            done_keys.add((row["model"], row["cohort"], row["problem_id"], int(row["seed"])))

    for model_key in args.models:
        cohorts, problems = build_cohorts(model_key)
        todo = [
            r
            for r in cohorts
            if (model_key, r["_cohort"], r["problem_id"], int(r["seed"])) not in done_keys
        ]
        print(f"=== Loading {model_key}: {len(todo)}/{len(cohorts)} traces to probe ===", flush=True)
        if not todo:
            continue
        engine = LatentEngine(model_dirs[model_key], device="cuda:0", dtype="bfloat16")
        try:
            for idx, row in enumerate(todo, start=1):
                prob = problems[row["problem_id"]]
                saved_emb = None
                if row.get("tensor_path"):
                    tpath = resolve_result_path(row["tensor_path"], REPO_ROOT)
                    if tpath.exists():
                        td = torch.load(tpath, map_location="cpu", weights_only=False)
                        saved_emb = td["latent_embeddings"]
                        del td
                res = probe_trajectory(
                    engine,
                    prob["problem"],
                    prob["gold"],
                    row,
                    saved_emb,
                    PROBE_GRID,
                )
                with args.out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                all_results.append(res)
                done_keys.add((model_key, row["_cohort"], row["problem_id"], int(row["seed"])))
                if idx % 20 == 0 or idx == len(todo):
                    print(
                        f"  [{model_key}] {idx}/{len(todo)} | last={row['problem_id']} "
                        f"T={res['replayed_latent_steps']} cat={res['category']}",
                        flush=True,
                    )
        finally:
            engine.close()
            torch.cuda.empty_cache()

    print_summary(all_results)


if __name__ == "__main__":
    main()
