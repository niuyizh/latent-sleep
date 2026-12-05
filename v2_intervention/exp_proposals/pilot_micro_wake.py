#!/usr/bin/env python3
"""V2 Pilot: Micro-Wake (Exiting Latent Space to Explicit/Discrete CoT) on Codex 300-Problem Frozen Cohorts.

Extracts strictly non-heldout target cohorts from Codex's verified 300-problem Latent-GRPO census:
  1. stall (19 problems): stall_trigger is not None
  2. degradation (12 problems): Type-1 (3) + Type-2 (9)
  3. control (30 problems): fixed-seed (20261205) sample from remaining 269 normal problems

Evaluates 5 core experimental conditions (with clean contiguous RoPE & Codex's exact strict boxed grader):
  - C1_baseline_latent: Native Latent-GRPO (exact replay verified against Codex census)
  - C2_t0_forced_exit: t=0 Forced-Exit (<think></think> direct answer, 0 soft tokens, no CoT)
  - C3a_t0_native_chat_cot: Native LLaMA-3.2-1B-Instruct chat template WITHOUT <think>, max 512 tokens
  - C3b_t0_think_discrete_cot: Checkpoint prompt WITH <think>, discrete token CoT from t=0, max 512 tokens
  - C4a_t3_clean_prompt_cot: Micro-Wake @ t=3 resetting KV to clean prompt KV (contiguous RoPE), max 512 tokens
      (both with <think> [C4a_think] and native chat without <think> [C4a_native])
  - C4b_t3_keep_latent_cot: Micro-Wake @ t=3 keeping t=1..3 soft-token KV (contiguous RoPE = p+3), max 512 tokens
  - C4c_t3_forced_exit: Reference forced-exit @ t=3 (0 CoT tokens)
  - C5a_trigger_kvclean_cot: Micro-Wake @ t_trigger (19 stall problems) after evicting contaminated KV
      [p+t_clean : p+t_trigger] with contiguous RoPE = p+t_clean, max 512 tokens
  - C5b_trigger_kvclean_cool3_cot: Same as C5a with 3-step '-' suppression on first 3 discrete tokens

Shared-GPU discipline:
  - torch.cuda.set_per_process_memory_fraction(0.25, device=0)
  - Strictly torch.inference_mode(), immediate cleanup of cache views.
  - Zero wall-clock latency reporting.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)

REPO_ROOT = Path("/nfs-data2/niuyizhuo/latent-sleep-exploration")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "v1_diagnosis" / "verified"))

from census import LANDMARK, MAX_LATENT, SETTINGS, entropy, prefix_view
from freeze import MANIFEST, rows
from latent_sleep.engine import LatentEngine
from summarize import read_census
from v1_diagnosis.audit.reproduce import crop_cache, forward_ids, grade, ones


MAX_COT_TOKENS = 512
CONTROL_SAMPLE_SEED = 20261205
CONTROL_SIZE = 30


def load_target_cohorts() -> list[dict[str, Any]]:
    """Locate Codex 300-problem GRPO census and deterministically select 19+12+30=61 problems."""
    manifest = rows(MANIFEST)
    prob_map = {m["problem_id"]: m for m in manifest}
    heldout = {
        r["problem_id"]
        for r in rows(REPO_ROOT / "results" / "v1" / "expanded" / "split.jsonl")
        if r.get("split_role") == "heldout"
    }
    grpo = read_census("grpo", manifest)
    assert len(grpo) == 300
    assert not ({r["problem_id"] for r in grpo} & heldout), "Heldout leak detected!"

    stalls = [r for r in grpo if r["stall_trigger"] is not None]
    degs = [r for r in grpo if r["stall_trigger"] is None and r["degradation"] != "none"]
    normals = [r for r in grpo if r["stall_trigger"] is None and r["degradation"] == "none"]
    assert len(stalls) == 19, f"Expected 19 stalls, got {len(stalls)}"
    assert len(degs) == 12, f"Expected 12 degradations, got {len(degs)}"
    assert sum(r["degradation"] == "type1" for r in degs) == 3
    assert sum(r["degradation"] == "type2" for r in degs) == 9

    rng = random.Random(CONTROL_SAMPLE_SEED)
    normals_sorted = sorted(normals, key=lambda r: r["index"])
    controls = sorted(rng.sample(normals_sorted, CONTROL_SIZE), key=lambda r: r["index"])

    selected: list[dict[str, Any]] = []
    for group_name, items in [("stall", stalls), ("degradation", degs), ("control", controls)]:
        for item in sorted(items, key=lambda r: r["index"]):
            selected.append(
                {
                    "group": group_name,
                    "problem": prob_map[item["problem_id"]]["problem"],
                    **item,
                }
            )
    assert len(selected) == 61 and len({x["problem_id"] for x in selected}) == 61
    return selected


def build_native_chat_ids(engine: LatentEngine, problem: str) -> torch.Tensor:
    """Build native LLaMA-3.2-1B-Instruct chat prompt WITHOUT trailing <think>."""
    messages = [
        {
            "role": "user",
            "content": "Please reason step by step, and put your final answer within \\boxed{}.\n"
            + problem,
        }
    ]
    text = engine.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if text.endswith("<think>"):
        text = text[: -len("<think>")]
    ids = engine.tokenizer(text, add_special_tokens=False)["input_ids"]
    return torch.tensor(ids, dtype=torch.long, device=engine.device).unsqueeze(0)


def greedy_decode_from_state(
    engine: LatentEngine,
    first_logits: torch.Tensor,
    base_cache: DynamicCache,
    rope_start: int,
    gold: str,
    max_tokens: int = MAX_COT_TOKENS,
    suppress_steps: int = 0,
    suppress_id: int | None = None,
    minus_id: int | None = None,
) -> dict[str, Any]:
    """Contiguous-RoPE greedy discrete decoding from an existing KV cache & next-token logits."""
    cache = prefix_view(base_cache, base_cache.get_seq_length())
    cur_len = cache.get_seq_length()
    assert cur_len == rope_start, f"Non-contiguous RoPE detected: cache={cur_len} vs rope_start={rope_start}"
    logits = first_logits
    ids: list[int] = []
    rope = rope_start
    ended_on_eos = False

    for step in range(max_tokens):
        eff = logits
        if suppress_id is not None and step < suppress_steps:
            eff = logits.clone()
            eff[:, suppress_id] = float("-inf")
        token = int(eff.argmax(dim=-1).item())
        ids.append(token)
        if token in engine.eos_ids:
            ended_on_eos = True
            break
        if step == max_tokens - 1:
            break
        x = torch.tensor([[token]], dtype=torch.long, device=engine.device)
        cur_len += 1
        logits, cache = forward_ids(engine, x, cache, ones(engine, cur_len), rope)
        rope += 1

    del cache
    text = engine.tokenizer.decode(ids, skip_special_tokens=False)
    graded = grade({"ids": ids, "text": text, "ended_on_eos": ended_on_eos}, gold)
    tail32 = ids[-min(32, len(ids)) :]
    minus_frac_tail = (
        sum(t == minus_id for t in tail32) / max(1, len(tail32))
        if minus_id is not None
        else 0.0
    )
    return {
        "strict_correct": bool(graded["strict_correct"]),
        "loose_correct": bool(graded["correct"]),
        "answer": graded["answer"],
        "explicit_tokens": len(ids),
        "ended_on_eos": ended_on_eos,
        "truncated_explicit": not ended_on_eos,
        "collapsed_minus_tail": bool(minus_frac_tail >= 0.8 and not ended_on_eos),
        "cache_len_start": base_cache.get_seq_length(),
        "rope_start": rope_start,
        "text_preview": text[:200],
    }


def forced_exit_from_cache(
    engine: LatentEngine,
    base_cache: DynamicCache,
    length: int,
    gold: str,
    max_tokens: int = 48,
) -> dict[str, Any]:
    """Exact replica of Codex census.readout: append </think> and greedily decode answer."""
    cache = prefix_view(base_cache, length)
    marker = torch.tensor([engine.end_think_ids], dtype=torch.long, device=engine.device)
    cur = length + marker.shape[1]
    logits, cache = forward_ids(engine, marker, cache, ones(engine, cur), length)
    res = greedy_decode_from_state(engine, logits, cache, cur, gold, max_tokens=max_tokens)
    del cache
    return res


def find_clean_prefix_step(
    top1_ids: list[int],
    entropies: list[float],
    cosines: list[float | None],
    t_trigger: int,
    minus_id: int,
) -> int:
    """First onset step t >= 3 where top1 == '-' or (entropy < 1.8 and cos > 0.85), clipped before t_trigger."""
    onset = t_trigger
    for t in range(3, min(len(top1_ids), t_trigger)):
        if top1_ids[t] == minus_id:
            onset = t
            break
        if entropies[t] < 1.8 and cosines[t] is not None and cosines[t] > 0.85:
            onset = t
            break
    return max(1, min(onset, t_trigger - 1))


def evaluate_problem(engine: LatentEngine, sample: dict[str, Any], minus_id: int) -> dict[str, Any]:
    """Run all V2 Micro-Wake conditions on one frozen problem with exact Codex replay."""
    problem = sample["problem"]
    gold = sample["gold"]
    seed = int(sample["seed"])

    # 1. Exact replay of Codex's Latent-GRPO trajectory to capture KV caches at t=0, t=3, t_clean, t_trigger, T
    engine.seed_all(seed)
    prompt_think = engine.build_prompt(problem)
    p = int(prompt_think.shape[1])
    assert p == int(sample["prompt_length"]), f"Prompt len mismatch: {p} vs {sample['prompt_length']}"

    hidden, logits_t0, cache, _ = engine._forward(input_ids=prompt_think, attention_length=p)
    logits = logits_t0
    recent = [hidden]
    top1_ids: list[int] = []
    entropies: list[float] = []
    cosines: list[float | None] = []
    logits_at_step: dict[int, torch.Tensor] = {0: logits_t0.detach().clone()}
    consecutive = 0
    trigger = None
    natural_end = False

    for t in range(MAX_LATENT + 1):
        top1 = int(logits.argmax().item())
        end = t < MAX_LATENT and top1 == engine.end_think_id
        raw_h = entropy(logits)
        adj = (
            None
            if len(recent) < 2
            else float(F.cosine_similarity(hidden.float().view(-1), recent[-2].float().view(-1), dim=0).item())
        )
        if end or t == MAX_LATENT:
            natural_end = end
            break
        consecutive = consecutive + 1 if adj is not None and adj > 0.995 and raw_h < 0.2 else 0
        if consecutive == 3 and trigger is None:
            trigger = t
        top1_ids.append(top1)
        entropies.append(raw_h)
        cosines.append(adj)
        embedding, *_ = engine._latent_embedding(logits, SETTINGS)
        hidden, logits, cache, _ = engine._forward(
            inputs_embeds=embedding.unsqueeze(1),
            cache=cache,
            attention_length=p + t + 1,
        )
        logits_at_step[t + 1] = logits.detach().clone()
        recent = [*recent[-2:], hidden]

    latent_steps = len(top1_ids)
    assert latent_steps == int(sample["latent_steps"]), (
        f"Replay length mismatch on {sample['problem_id']}: {latent_steps} vs {sample['latent_steps']}"
    )
    assert trigger == sample["stall_trigger"], (
        f"Replay trigger mismatch on {sample['problem_id']}: {trigger} vs {sample['stall_trigger']}"
    )
    assert top1_ids == sample["latent_top1_ids"], f"Top1 mismatch on {sample['problem_id']}"

    # C1: Baseline (verify exact match with Codex census final)
    c1_out = forced_exit_from_cache(engine, cache, p + latent_steps, gold, max_tokens=48)
    assert c1_out["strict_correct"] == bool(sample["final"]["strict_correct"]), (
        f"Baseline final mismatch on {sample['problem_id']}"
    )
    c1_out["latent_steps"] = latent_steps

    # C2: t=0 Forced-Exit (verify exact match with Codex census t0)
    c2_out = forced_exit_from_cache(engine, cache, p, gold, max_tokens=48)
    assert c2_out["strict_correct"] == bool(sample["t0"]["strict_correct"]), (
        f"t0 mismatch on {sample['problem_id']}"
    )
    c2_out["latent_steps"] = 0

    # C3a: Native LLaMA-3.2-1B-Instruct chat prompt WITHOUT <think> (Explicit CoT upper-bound test)
    native_ids = build_native_chat_ids(engine, problem)
    p_native = int(native_ids.shape[1])
    native_logits, native_cache = forward_ids(engine, native_ids, None, ones(engine, p_native), 0)
    c3a_out = greedy_decode_from_state(
        engine, native_logits, native_cache, p_native, gold, max_tokens=MAX_COT_TOKENS, minus_id=minus_id
    )
    c3a_out["latent_steps"] = 0
    del native_cache

    # C3b: Prompt WITH <think>, discrete CoT from t=0 (checkpoint's native discrete mode)
    prompt_cache_0 = crop_cache(cache, p)
    c3b_out = greedy_decode_from_state(
        engine, logits_at_step[0], prompt_cache_0, p, gold, max_tokens=MAX_COT_TOKENS, minus_id=minus_id
    )
    c3b_out["latent_steps"] = 0

    # C4: Early Micro-Wake @ t=3
    reached_t3 = latent_steps >= LANDMARK
    if reached_t3:
        # C4a_think: Evict t=1..3 soft tokens -> clean Prompt KV (<think>), contiguous RoPE = p, then discrete CoT
        c4a_think = greedy_decode_from_state(
            engine, logits_at_step[0], prompt_cache_0, p, gold, max_tokens=MAX_COT_TOKENS, minus_id=minus_id
        )
        c4a_think["latent_steps"] = LANDMARK
        c4a_think["intervened"] = True
        assert c4a_think["strict_correct"] == c3b_out["strict_correct"]

        # C4a_native: Evict t=1..3 + <think> -> clean native chat KV, contiguous RoPE = p_native
        c4a_native = dict(c3a_out)
        c4a_native["latent_steps"] = LANDMARK
        c4a_native["intervened"] = True

        # C4b_keep: Keep t=1..3 soft-token KV (len = p+3, contiguous RoPE = p+3), switch to discrete CoT
        cache_t3 = crop_cache(cache, p + LANDMARK)
        c4b_keep = greedy_decode_from_state(
            engine,
            logits_at_step[LANDMARK],
            cache_t3,
            p + LANDMARK,
            gold,
            max_tokens=MAX_COT_TOKENS,
            minus_id=minus_id,
        )
        c4b_keep["latent_steps"] = LANDMARK
        c4b_keep["intervened"] = True

        # C4c_forced_exit_t3: Reference forced-exit @ t=3 (0 CoT tokens)
        c4c_exit = forced_exit_from_cache(engine, cache_t3, p + LANDMARK, gold, max_tokens=48)
        c4c_exit["latent_steps"] = LANDMARK
        c4c_exit["intervened"] = True
        del cache_t3
    else:
        # Trajectory naturally ended before t=3 -> no intervention fires (passthrough baseline)
        c4a_think = {**c1_out, "intervened": False}
        c4a_native = {**c1_out, "intervened": False}
        c4b_keep = {**c1_out, "intervened": False}
        c4c_exit = {**c1_out, "intervened": False}

    # C5: Post-Escape Micro-Wake @ t_trigger (active only when stall_trigger is not None)
    t_clean = None
    if trigger is not None:
        t_clean = find_clean_prefix_step(top1_ids, entropies, cosines, trigger, minus_id)
        cache_clean = crop_cache(cache, p + t_clean)
        # C5a: Physical eviction of contaminated KV [p+t_clean : p+trigger], contiguous RoPE = p+t_clean
        c5a = greedy_decode_from_state(
            engine,
            logits_at_step[t_clean],
            cache_clean,
            p + t_clean,
            gold,
            max_tokens=MAX_COT_TOKENS,
            minus_id=minus_id,
        )
        c5a["latent_steps"] = trigger
        c5a["t_clean"] = t_clean
        c5a["intervened"] = True

        # C5b: Same contiguous-RoPE KV eviction + 3-step '-' suppression
        c5b = greedy_decode_from_state(
            engine,
            logits_at_step[t_clean],
            cache_clean,
            p + t_clean,
            gold,
            max_tokens=MAX_COT_TOKENS,
            suppress_steps=3,
            suppress_id=minus_id,
            minus_id=minus_id,
        )
        c5b["latent_steps"] = trigger
        c5b["t_clean"] = t_clean
        c5b["intervened"] = True

        # C5c: Full latent eviction at trigger (contiguous RoPE = p, clean prompt KV with <think>)
        c5c = dict(c3b_out)
        c5c["latent_steps"] = trigger
        c5c["t_clean"] = 0
        c5c["intervened"] = True
        del cache_clean
    else:
        c5a = {**c1_out, "t_clean": None, "intervened": False}
        c5b = {**c1_out, "t_clean": None, "intervened": False}
        c5c = {**c1_out, "t_clean": None, "intervened": False}

    del cache, prompt_cache_0

    return {
        "group": sample["group"],
        "problem_id": sample["problem_id"],
        "dataset": sample["dataset"],
        "index": int(sample["index"]),
        "seed": seed,
        "gold": gold,
        "degradation": sample["degradation"],
        "stall_trigger": trigger,
        "t_clean": t_clean,
        "prompt_length": p,
        "native_prompt_length": p_native,
        "baseline_latent_steps": latent_steps,
        "reached_t3": reached_t3,
        "conditions": {
            "C1_baseline_latent": c1_out,
            "C2_t0_forced_exit": c2_out,
            "C3a_t0_native_chat_cot": c3a_out,
            "C3b_t0_think_discrete_cot": c3b_out,
            "C4a_t3_clean_prompt_cot": c4a_think,
            "C4a_t3_clean_native_cot": c4a_native,
            "C4b_t3_keep_latent_cot": c4b_keep,
            "C4c_t3_forced_exit": c4c_exit,
            "C5a_trigger_kvclean_cot": c5a,
            "C5b_trigger_kvclean_cool3_cot": c5b,
            "C5c_trigger_fullreset_cot": c5c,
        },
    }


def summarize_results(result_rows: list[dict[str, Any]]) -> None:
    by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in result_rows:
        by_g[r["group"]].append(r)

    cond_order = [
        "C1_baseline_latent",
        "C2_t0_forced_exit",
        "C3a_t0_native_chat_cot",
        "C3b_t0_think_discrete_cot",
        "C4a_t3_clean_prompt_cot",
        "C4a_t3_clean_native_cot",
        "C4b_t3_keep_latent_cot",
        "C4c_t3_forced_exit",
        "C5a_trigger_kvclean_cot",
        "C5b_trigger_kvclean_cool3_cot",
        "C5c_trigger_fullreset_cot",
    ]

    print("\n" + "=" * 118)
    print("V2 MICRO-WAKE PILOT SUMMARY (Strict Numerical \\boxed{} Grading)")
    print("=" * 118)
    for grp_name in ["stall", "degradation", "control"]:
        items = by_g.get(grp_name, [])
        if not items:
            continue
        n = len(items)
        n_t3 = sum(x["reached_t3"] for x in items)
        print(f"\n[{grp_name.upper()}] n={n} (reached_t3={n_t3}/{n})")
        print(
            f"  {'Condition':31s} | {'Strict Acc':14s} | {'Loose Acc':11s} | {'Gain/Loss':10s} | "
            f"{'Latent':7s} | {'Explicit':8s} | {'Total':7s} | {'MinusCol':8s}"
        )
        print("  " + "-" * 110)
        for c in cond_order:
            if grp_name != "stall" and c.startswith("C5"):
                continue
            cs = [x["conditions"][c] for x in items]
            base = [x["conditions"]["C1_baseline_latent"] for x in items]
            strict_ok = sum(y["strict_correct"] for y in cs)
            loose_ok = sum(y["loose_correct"] for y in cs)
            gain = sum((not b["strict_correct"]) and y["strict_correct"] for b, y in zip(base, cs))
            loss = sum(b["strict_correct"] and (not y["strict_correct"]) for b, y in zip(base, cs))
            lat = float(np.mean([y["latent_steps"] for y in cs]))
            exp = float(np.mean([y["explicit_tokens"] for y in cs]))
            tot = lat + exp
            mcol = sum(y["collapsed_minus_tail"] for y in cs)
            print(
                f"  {c:31s} | {strict_ok:2d}/{n:2d} ({100*strict_ok/n:5.1f}%) | "
                f"{loose_ok:2d}/{n:2d} ({100*loose_ok/n:4.1f}%) | +{gain:2d} / -{loss:2d}  | "
                f"{lat:7.1f} | {exp:8.1f} | {tot:7.1f} | {mcol:2d}/{n:2d}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "v2_intervention" / "exp_proposals" / "outputs",
    )
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        all_rows = [
            r for p in sorted(args.out_dir.glob("micro_wake_shard*.jsonl")) for r in rows(p)
        ]
        summarize_results(all_rows)
        return

    cohorts = load_target_cohorts()
    my_items = [item for idx, item in enumerate(cohorts) if idx % args.shards == args.shard]
    out_path = args.out_dir / f"micro_wake_shard{args.shard}.jsonl"
    done = {r["problem_id"] for r in rows(out_path)}
    todo = [item for item in my_items if item["problem_id"] not in done]

    print(
        f"=== Micro-Wake Pilot shard {args.shard}/{args.shards}: {len(todo)}/{len(my_items)} pending ===",
        flush=True,
    )
    if todo:
        engine = LatentEngine(
            REPO_ROOT / "models" / "latent-grpo-top10", device="cuda:0", dtype="bfloat16"
        )
        minus_id = int(engine.tokenizer("-", add_special_tokens=False)["input_ids"][0])
        try:
            with torch.inference_mode(), out_path.open("a", encoding="utf-8") as fh:
                for idx, item in enumerate(todo, start=1):
                    res = evaluate_problem(engine, item, minus_id)
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fh.flush()
                    c = res["conditions"]
                    print(
                        f"  [shard {args.shard}] {idx:2d}/{len(todo)} {res['group']:11s} {res['problem_id']:16s} | "
                        f"base={int(c['C1_baseline_latent']['strict_correct'])} "
                        f"t0={int(c['C2_t0_forced_exit']['strict_correct'])} "
                        f"nat={int(c['C3a_t0_native_chat_cot']['strict_correct'])} "
                        f"disc0={int(c['C3b_t0_think_discrete_cot']['strict_correct'])} "
                        f"keep3={int(c['C4b_t3_keep_latent_cot']['strict_correct'])} "
                        f"trig={int(c['C5a_trigger_kvclean_cot']['strict_correct'])}",
                        flush=True,
                    )
        finally:
            engine.close()
            torch.cuda.empty_cache()

    if args.shards == 1:
        summarize_results(rows(out_path))


if __name__ == "__main__":
    main()
