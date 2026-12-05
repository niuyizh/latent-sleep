#!/usr/bin/env python3
"""Independent reproductions of the RoPE and GRPO zero-step risks."""
from __future__ import annotations

import argparse
import copy
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from latent_sleep.data import extract_answer, is_correct
from latent_sleep.engine import GenerationSettings, LatentEngine
from latent_sleep.experiments import append_jsonl, read_result_rows
from latent_sleep.result_paths import resolve_result_path


AUDIT = ROOT / "v1_diagnosis" / "audit"
EXPLORER = ROOT / "v1_diagnosis" / "exp_proposals" / "outputs"
NUMERIC_BOX = re.compile(r"\\boxed\s*\{\s*([-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*\}")


def exact_number(value: str) -> Fraction | None:
    try:
        return Fraction(value.strip().replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None


def grade(decoding: dict[str, Any], gold: str) -> dict[str, Any]:
    text = decoding["text"]
    predicted = extract_answer(text)
    boxes = NUMERIC_BOX.findall(text)
    strict_number = exact_number(boxes[-1]) if len(boxes) == 1 else None
    return {
        **decoding,
        "answer": predicted,
        "correct": bool(is_correct(predicted, gold)),
        "strict_correct": strict_number is not None and strict_number == exact_number(gold),
    }


def corpus(model: str) -> tuple[dict[str, dict], dict[tuple, dict]]:
    problems = {row["problem_id"]: row for row in read_result_rows(ROOT / "results/split.jsonl")}
    problems.update({
        row["problem_id"]: row
        for row in read_result_rows(ROOT / "results/v1/expanded/split.jsonl")
        if row["split_role"] != "heldout"
    })
    paths = {"v0_e1": ROOT / f"results/trajectories/{model}.jsonl"}
    for protocol in ("official", "unified_topk"):
        paths[protocol] = ROOT / f"results/v1/expanded/{model}__{protocol}.jsonl"
    sources = {
        (protocol, row["problem_id"], int(row["seed"])): row
        for protocol, path in paths.items()
        for row in read_result_rows(path)
        if row.get("split_role") != "heldout"
    }
    return problems, sources


def source_key(row: dict) -> tuple:
    return row["protocol"], row["problem_id"], int(row["seed"])


def latent_inputs(engine: LatentEngine, problem: str, source: dict) -> tuple[torch.Tensor, str]:
    if source.get("tensor_path"):
        path = resolve_result_path(source["tensor_path"], ROOT)
        if path.is_file():
            artifact = torch.load(path, map_location="cpu", weights_only=False)
            embeds = artifact["latent_embeddings"]
            assert len(embeds) == source["latent_steps"]
            return embeds, "saved_bf16"
    trace = engine.generate(problem, source["seed"], GenerationSettings(**source["settings"]))
    assert trace.explicit_text == source["final_text"], source["problem_id"]
    assert trace.latent_top1_ids == source["latent_top1_ids"], source["problem_id"]
    assert len(trace.latent_embeddings) == source["latent_steps"]
    return torch.stack(trace.latent_embeddings).to(dtype=torch.bfloat16), "seed_replay"


def crop_cache(cache: DynamicCache, keep: int) -> DynamicCache:
    # Clone the slices so the new cache holds no storage for dropped entries.
    return DynamicCache.from_legacy_cache(tuple(
        (keys[..., :keep, :].clone(), values[..., :keep, :].clone())
        for keys, values in cache.to_legacy_cache()
    ))


def forward_ids(engine: LatentEngine, ids: torch.Tensor, cache: DynamicCache | None,
                mask: torch.Tensor, rope_start: int) -> tuple[torch.Tensor, DynamicCache]:
    past = cache.get_seq_length() if cache is not None else 0
    width = ids.shape[1]
    assert mask.shape == (1, past + width)
    offsets = torch.arange(width, device=engine.device)
    lm = engine.model(
        input_ids=ids, past_key_values=cache, attention_mask=mask,
        cache_position=past + offsets, position_ids=(rope_start + offsets)[None, :],
        use_cache=True, logits_to_keep=1, return_dict=True,
    )
    assert lm.past_key_values.get_seq_length() == past + width
    return lm.logits[:, -1, :].float(), lm.past_key_values


def ones(engine: LatentEngine, width: int) -> torch.Tensor:
    return torch.ones((1, width), dtype=torch.long, device=engine.device)


def prepare_exit(engine: LatentEngine, cache: DynamicCache,
                 mask: torch.Tensor, rope_start: int) -> tuple:
    marker = torch.tensor([engine.end_think_ids], device=engine.device)
    full_mask = torch.cat((mask, torch.ones_like(marker)), dim=1)
    logits, after = forward_ids(engine, marker, copy.deepcopy(cache), full_mask, rope_start)
    return logits, after, full_mask, rope_start + marker.shape[1]


def decode(engine: LatentEngine, state: tuple, *,
           cap: int, seed: int | None = None) -> dict[str, Any]:
    logits, cache, mask, rope_next = state
    cache = copy.deepcopy(cache)
    if seed is not None:
        engine.seed_all(seed)
    tokens = []
    for _ in range(cap):
        token = int(logits.argmax().item()) if seed is None else engine._sample_token(logits, 0.6, 0.95)
        tokens.append(token)
        if token in engine.eos_ids:
            break
        token_tensor = torch.tensor([[token]], device=engine.device)
        mask = torch.cat((mask, torch.ones_like(token_tensor)), dim=1)
        logits, cache = forward_ids(engine, token_tensor, cache, mask, rope_next)
        rope_next += 1
    return {
        "ids": tokens, "text": engine.tokenizer.decode(tokens, skip_special_tokens=False),
        "ended_on_eos": tokens[-1] in engine.eos_ids,
    }


def first_logit_distance(a: tuple, b: tuple) -> dict[str, float]:
    scores_a, scores_b = a[0], b[0]
    return {
        "max_abs_logit": float((scores_a - scores_b).abs().max().item()),
        "probability_tv": float((scores_a.softmax(-1) - scores_b.softmax(-1)).abs().sum().item() / 2),
    }


def rope_experiment(engine: LatentEngine, model: str, output: Path) -> None:
    problems, sources = corpus(model)
    original = read_result_rows(EXPLORER / "probe1_forced_exit.jsonl")
    unique = {source_key(row): row for row in original if row["model"] == model}
    originals_3b = read_result_rows(EXPLORER / "probe3bc_degraded_controls.jsonl")
    wanted = [
        row for row in unique.values()
        if not row["final_greedy_correct"] and row["any_correct_step"]
        and row["replayed_latent_steps"] >= 3
        and (model == "latent_sft" or row["problem_id"] == "gsm8k_hard:265")
    ]
    controls = sorted((
        row for row in unique.values()
        if row["category"] == "final_correct" and row["replayed_latent_steps"] >= 4
    ), key=lambda row: (bool(row["step0_correct"]), row["problem_id"]))[:10] if model == "latent_sft" else []
    assert len(wanted) == (4 if model == "latent_sft" else 1)
    assert len(controls) == (10 if model == "latent_sft" else 0)
    for probe in wanted + controls:
        key = source_key(probe)
        problem = problems[probe["problem_id"]]
        gold = problem["gold"]
        source = sources[key]
        embs, replay_mode = latent_inputs(engine, problem["problem"], source)
        count = len(embs)
        prefix = engine.replay_prefix(problem["problem"], embs, count)
        full = prefix.cache.get_seq_length()
        prompt_len = full - count
        assert full == prefix.attention_length == engine.build_prompt(problem["problem"]).shape[1] + count
        full_state = prepare_exit(engine, prefix.cache, ones(engine, full), full)
        full_answer = grade(decode(engine, full_state, cap=64), gold)
        step0 = crop_cache(prefix.cache, prompt_len)
        step0_state = prepare_exit(engine, step0, ones(engine, prompt_len), prompt_len)
        step0_answer = grade(decode(engine, step0_state, cap=64), gold)
        assert full_answer["correct"] == probe["final_greedy_correct"]
        assert step0_answer["correct"] == probe["step0_correct"]

        for keep_latent in ([count // 2] if model == "latent_sft" else [count // 2, 0]):
            keep = prompt_len + keep_latent
            clean_mask = ones(engine, keep)
            masked = ones(engine, full)
            masked[:, keep:] = 0
            cropped = crop_cache(prefix.cache, keep)
            replay = engine.replay_prefix(problem["problem"], embs, keep_latent)
            assert all(
                torch.equal(kept_k, replay_k) and torch.equal(kept_v, replay_v)
                for (kept_k, kept_v), (replay_k, replay_v) in
                zip(cropped.to_legacy_cache(), replay.cache.to_legacy_cache(), strict=True)
            ), f"crop/replay mismatch: {key}"
            pad_id = engine.tokenizer.eos_token_id
            pad = torch.full((1, full - keep), pad_id, dtype=torch.long, device=engine.device)
            _, dummy_cache = forward_ids(engine, pad, copy.deepcopy(cropped), masked, keep)
            arm_parameters = {
                "full_visible": (prefix.cache, ones(engine, full), full),
                "in_place_mask": (prefix.cache, masked, full),
                "crop_keep_rope": (cropped, clean_mask, full),
                "crop_reset_rope": (cropped, clean_mask, keep),
                "masked_dummy_padding": (dummy_cache, masked, full),
            }
            arm_states = {name: prepare_exit(engine, *args) for name, args in arm_parameters.items()}
            arms = {
                name: {
                    **grade(decode(engine, state, cap=64), gold),
                    "cache_length_before_marker": arm_parameters[name][0].get_seq_length(),
                    "visible_keys_before_marker": int(arm_parameters[name][1].sum().item()),
                    "marker_rope_start": arm_parameters[name][2],
                }
                for name, state in arm_states.items()
            }
            legacy = next(row for row in originals_3b if
                          row["model"] == model and row["protocol"] == probe["protocol"]
                          and row["problem_id"] == probe["problem_id"] and row["T"] == count
                          and row["method"] == (
                              "kv_mask_all_latent" if keep_latent == 0 else
                              "ctrl_kv_mask_tail_half" if probe in controls else "kv_mask_tail_half"
                          ))
            append_jsonl(output, {
                "model": model, "category": "control" if probe in controls else "degraded",
                "source": key, "gold": gold, "T": count, "t_keep": keep_latent,
                "prompt_len": prompt_len, "source_mode": replay_mode,
                "crop_matches_replay_kv": True, "step0": step0_answer, "arms": arms,
                "explorer_mask_text_exact": arms["in_place_mask"]["text"][:160] == legacy["explicit_text"],
                "explorer_mask_correct_exact": arms["in_place_mask"]["correct"] == legacy["correct"],
                "mask_vs_crop_keep": first_logit_distance(arm_states["in_place_mask"], arm_states["crop_keep_rope"]),
                "mask_vs_dummy": first_logit_distance(arm_states["in_place_mask"], arm_states["masked_dummy_padding"]),
                "crop_keep_vs_reset": first_logit_distance(arm_states["crop_keep_rope"], arm_states["crop_reset_rope"]),
            })
        print(f"rope {model} {probe['problem_id']} completed", flush=True)


def shortcut_experiment(engine: LatentEngine, output: Path, shard: int, shards: int) -> None:
    problems, sources = corpus("latent_grpo")
    original = [
        row for row in read_result_rows(EXPLORER / "probe1_forced_exit.jsonl")
        if row["model"] == "latent_grpo"
        and row["cohort"] in {"v0_census_50", "v1_hard_dev_census_30"}
    ]
    assert len(original) == len({row["problem_id"] for row in original}) == 80
    for index, probe in enumerate(original):
        if index % shards != shard:
            continue
        key = source_key(probe)
        sample = problems[probe["problem_id"]]
        problem, gold = sample["problem"], sample["gold"]
        source = sources[key]
        embs, replay_mode = latent_inputs(engine, problem, source)
        prompt = engine.build_prompt(problem)
        marker = torch.tensor([engine.end_think_ids], device=engine.device)
        assert prompt[0, -len(engine.think_ids):].tolist() == engine.think_ids
        assert engine.tokenizer.decode(prompt[0], skip_special_tokens=False).endswith("<think>")
        p = prompt.shape[1]
        t0_logits, t0_cache = forward_ids(engine, prompt, None, ones(engine, p), 0)
        t0 = prepare_exit(engine, t0_cache, ones(engine, p), p)
        fused = torch.cat((prompt, marker), dim=1)
        fused_mask = ones(engine, fused.shape[1])
        fused_logits, fused_cache = forward_ids(engine, fused, None, fused_mask, 0)
        t0_fused = fused_logits, fused_cache, fused_mask, fused.shape[1]
        final_prefix = engine.replay_prefix(problem, embs, len(embs))
        assert final_prefix.cache.get_seq_length() == p + len(embs)
        t_final = prepare_exit(engine, final_prefix.cache, ones(engine, p + len(embs)), p + len(embs))
        greedy0 = grade(decode(engine, t0, cap=48), gold)
        greedy_fused = grade(decode(engine, t0_fused, cap=48), gold)
        greedy_final = grade(decode(engine, t_final, cap=48), gold)
        paired = [
            {
                "seed": seed,
                "t0": grade(decode(engine, t0, cap=128, seed=seed), gold),
                "t_final": grade(decode(engine, t_final, cap=128, seed=seed), gold),
            }
            for seed in range(202612050, 202612055)
        ]
        append_jsonl(output, {
            "source": key, "cohort": probe["cohort"], "gold": gold, "T": len(embs),
            "source_mode": replay_mode, "prompt_length": p, "marker_ids": engine.end_think_ids,
            "t0_natural_stop": int(t0_logits.argmax().item()) == engine.end_think_id,
            "t0_rope_start": p, "t_final_rope_start": p + len(embs),
            "greedy_t0": greedy0, "greedy_fused_t0": greedy_fused, "greedy_final": greedy_final,
            "explorer_t0_text_exact": greedy0["text"][:160] == probe["checkpoints"][0]["explicit_text"],
            "explorer_final_text_exact": greedy_final["text"][:160] == probe["checkpoints"][-1]["explicit_text"],
            "fused_vs_segmented": first_logit_distance(t0_fused, t0), "paired": paired,
        })
        print(f"shortcut {index + 1}/80 {probe['problem_id']} completed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", choices=("rope", "shortcut"))
    parser.add_argument("--model", choices=("latent_sft", "latent_grpo"), default="latent_grpo")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("require 0 <= shard < shards")
    if args.audit == "shortcut" and args.model != "latent_grpo":
        parser.error("shortcut audit targets GRPO")
    output = args.output or AUDIT / "outputs" / f"{args.audit}__{args.model}__{args.shard}.jsonl"
    if output.exists():
        parser.error(f"existing result {output}; supply a fresh path to avoid double counting")
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)
    slug = "latent-sft-top10" if args.model == "latent_sft" else "latent-grpo-top10"
    engine = LatentEngine(ROOT / "models" / slug, device="cuda:0", dtype="bfloat16")
    try:
        with torch.inference_mode():
            if args.audit == "rope":
                rope_experiment(engine, args.model, output)
            else:
                shortcut_experiment(engine, output, args.shard, args.shards)
        print(f"peak_reserved_bytes={torch.cuda.max_memory_reserved(0)}", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
