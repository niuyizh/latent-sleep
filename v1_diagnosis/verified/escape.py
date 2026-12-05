"""Re-run 3A at its original trigger with independent physical and RoPE positions."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from census import HERE, ROOT, SETTINGS, LatentEngine, append_jsonl, entropy, ones, prefix_view, rows
from latent_sleep.result_paths import resolve_result_path


# mask kind, first-embedding projection, suppression window
ARMS = {
    "full_raw": ("full", False, 0),
    "full_pc1": ("full", True, 0),
    "mask_raw": ("mask", False, 0),
    "mask_pc1": ("mask", True, 0),
    "full_pc1_cool3": ("full", True, 3),
    "mask_pc1_cool3": ("mask", True, 3),
    "crop_pc1_same_rope": ("crop_same", True, 0),
    "crop_pc1_reset_rope": ("crop_reset", True, 0),
}


def original_cases() -> list[dict]:
    saved = rows(ROOT / "v1_diagnosis/exp_proposals/outputs/probe3_causal_intervention.jsonl")
    expanded = ROOT / "results/v1/expanded"
    problems = {
        row["problem_id"]: row["problem"]
        for row in rows(expanded / "split.jsonl") if row["split_role"] == "development"
    }
    original = {}
    for row in saved:
        if row.get("exp") == "3A_stalled_grpo" and row.get("timing") == "t_trigger" and row.get("method") == "baseline_continue":
            original.setdefault((row["protocol"], row["problem_id"]), []).append(row)
    assert len(original) == 13 and all(len(trials) == 3 for trials in original.values())
    source_rows = {
        protocol: rows(expanded / f"latent_grpo__{protocol}.jsonl")
        for protocol in ("official", "unified_topk")
    }
    cases = []
    for (protocol, problem_id), trials in original.items():
        first = trials[0]
        candidates = [
            row for row in source_rows[protocol] if row["problem_id"] == problem_id
            and row["split_role"] == "development" and row["joint_stall_trigger"] is not None
            and row.get("tensor_path")
        ]
        source = min(candidates, key=lambda row: row["path_index"])
        assert source["joint_stall_trigger"] == first["t_trigger"] == first["t_int"]
        cases.append({
            "source": source, "problem": problems[problem_id],
            "trigger": first["t_trigger"], "clean": first["t_clean"],
            "seeds": [row["seed"] for row in sorted(trials, key=lambda row: row["trial"])],
        })
    return cases


def project(embeddings: torch.Tensor, t: int) -> torch.Tensor:
    chunk = embeddings[max(0, t - 5):t + 1].float()
    _, _, vh = torch.linalg.svd(chunk, full_matrices=False)
    vector = chunk[-1]
    direction = F.normalize(vh[0], dim=0)
    result = vector - torch.dot(vector, direction) * direction
    return F.normalize(result, dim=0) * vector.norm()


def forward_embedding(engine: LatentEngine, cache: DynamicCache, mask: torch.Tensor,
                      rope_position: int, embedding: torch.Tensor) -> tuple:
    physical_position = cache.get_seq_length()
    assert mask.shape == (1, physical_position + 1)
    output = engine.model.model(
        inputs_embeds=embedding.to(engine.device, dtype=engine.dtype).view(1, 1, -1),
        past_key_values=cache,
        attention_mask=mask,
        cache_position=torch.tensor([physical_position], device=engine.device),
        position_ids=torch.tensor([[rope_position]], device=engine.device),
        use_cache=True,
        return_dict=True,
    )
    hidden = output.last_hidden_state[:, -1, :]
    assert output.past_key_values.get_seq_length() == physical_position + 1
    return hidden, engine.model.lm_head(hidden).float(), output.past_key_values


def continue_latent(engine: LatentEngine, base: DynamicCache, mask: torch.Tensor,
                    position: int, first_embedding: torch.Tensor, seed: int,
                    budget: int, suppress: int, minus_id: int) -> dict:
    engine.seed_all(seed)
    cache = prefix_view(base, base.get_seq_length())
    rope = position
    embedding = first_embedding
    top1_tokens = []
    natural_end = False
    policy_end = False
    cooling_end = False
    reentered_stall = False
    previous = None
    run = 0
    for step in range(budget):
        mask = torch.cat((mask, ones(engine, 1)), dim=1)
        hidden, logits, cache = forward_embedding(engine, cache, mask, rope, embedding)
        rope += 1
        if step + 1 == budget:
            break
        top1 = int(logits.argmax().item())
        top1_tokens.append(top1)
        h = hidden.float().view(-1)
        if previous is not None:
            adjacent = float(F.cosine_similarity(h, previous, dim=0).item())
            run = run + 1 if adjacent > 0.995 and entropy(logits) < 0.2 else 0
            reentered_stall |= run >= 3
        previous = h
        if step < suppress:
            logits = logits.clone()
            logits[:, minus_id] = -torch.inf
        if int(logits.argmax().item()) == engine.end_think_id:
            policy_end = True
            natural_end = top1 == engine.end_think_id
            cooling_end = not natural_end
            break
        embedding, *_ = engine._latent_embedding(logits, SETTINGS)
    return {
        "natural_end": natural_end, "policy_end": policy_end,
        "cooling_induced_end": cooling_end, "reentered_stall": reentered_stall,
        "latent_steps": step + 1, "budget": budget, "post_intervention_raw_top1": top1_tokens,
    }


def run_case(engine: LatentEngine, case: dict, output: Path, done: set[tuple]) -> None:
    source = case["source"]
    problem, protocol = source["problem_id"], source["protocol"]
    t, clean = case["trigger"], case["clean"]
    path = resolve_result_path(source["tensor_path"], ROOT)
    embs = torch.load(path, weights_only=False, map_location="cpu")["latent_embeddings"]
    prefix = engine.replay_prefix(case["problem"], embs, t)
    total = prefix.attention_length
    keep = total - t + clean
    cropped = prefix_view(prefix.cache, keep)
    full_mask = ones(engine, total)
    mask = full_mask.clone()
    mask[:, keep:] = 0
    crop_mask = ones(engine, keep)
    projected = project(embs, t)
    budget = max(8, source["settings"]["max_latent_steps"] - t)
    minus_id = engine.tokenizer("-", add_special_tokens=False)["input_ids"][0]
    variants = {
        "full": (prefix.cache, full_mask, total),
        "mask": (prefix.cache, mask, total),
        "crop_same": (cropped, crop_mask, total),
        "crop_reset": (cropped, crop_mask, keep),
    }
    for arm, (kind, projection, suppress) in ARMS.items():
        cache, attn, start = variants[kind]
        for seed in case["seeds"]:
            if (protocol, problem, arm, seed) in done:
                continue
            result = continue_latent(
                engine, cache, attn, start, projected if projection else embs[t],
                seed, budget, suppress, minus_id,
            )
            append_jsonl(output, {
                "protocol": protocol, "problem_id": problem, "seed": seed,
                "arm": arm, "source_seed": source["seed"], "trigger": t, "clean": clean,
                "cache_length": cache.get_seq_length(), "rope_start": start,
                "visible_prefix": int(attn.sum().item()), **result,
            })
    print(f"escape {protocol} {problem} finished", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("require 0 <= shard < shards")
    cases = original_cases()[args.shard::args.shards]
    output = HERE / "outputs" / f"escape-{args.shard}.jsonl"
    previous = rows(output)
    done = {(r["protocol"], r["problem_id"], r["arm"], r["seed"]) for r in previous}
    valid = {
        (c["source"]["protocol"], c["source"]["problem_id"], arm, seed)
        for c in cases for arm in ARMS for seed in c["seeds"]
    }
    if done - valid or len(done) != len(previous):
        raise ValueError(f"Existing records are incompatible with shard: {output}")
    if done == valid:
        print(f"Complete escape shard {args.shard}: {len(previous)} records", flush=True)
        return
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)
    engine = LatentEngine(ROOT / "models/latent-grpo-top10", device="cuda:0", dtype="bfloat16")
    try:
        with torch.inference_mode():
            for case in cases:
                run_case(engine, case, output, done)
        print(f"peak_reserved_bytes={torch.cuda.max_memory_reserved(0)}", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
