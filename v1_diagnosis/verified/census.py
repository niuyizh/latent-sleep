"""Single-path dense Forced-Exit census with a fixed t=3 landmark."""
from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from freeze import HERE, MANIFEST, ROOT, rows

sys.path.insert(0, str(ROOT))
from latent_sleep.engine import GenerationSettings, LatentEngine
from latent_sleep.experiments import append_jsonl
from v1_diagnosis.audit.reproduce import forward_ids, grade, ones


LANDMARK = 3
MAX_LATENT = 128
MAX_EXPLICIT = 48
SETTINGS = GenerationSettings(
    max_latent_steps=MAX_LATENT, add_gumbel_noise=True, noise_mode="sft_topk",
)
MODELS = {"sft": "latent-sft-top10", "grpo": "latent-grpo-top10"}


def prefix_view(cache: DynamicCache, length: int) -> DynamicCache:
    # DynamicCache.update replaces each layer's tensor with a concatenation.
    # No existing K/V elements are written by the new cache's forward.
    return DynamicCache.from_legacy_cache(tuple(
        (keys[..., :length, :], values[..., :length, :])
        for keys, values in cache.to_legacy_cache()
    ))


def readout(engine: LatentEngine, base: DynamicCache, length: int, gold: str) -> dict:
    cache = prefix_view(base, length)
    marker = torch.tensor([engine.end_think_ids], device=engine.device)
    current = length + marker.shape[1]
    logits, cache = forward_ids(engine, marker, cache, ones(engine, current), length)
    ids = []
    for i in range(MAX_EXPLICIT):
        token = int(logits.argmax().item())
        ids.append(token)
        if token in engine.eos_ids or i == MAX_EXPLICIT - 1:
            break
        x = torch.tensor([[token]], device=engine.device)
        logits, cache = forward_ids(engine, x, cache, ones(engine, current + 1), current)
        current += 1
    return grade({
        "ids": ids, "text": engine.tokenizer.decode(ids, skip_special_tokens=False),
        "ended_on_eos": ids[-1] in engine.eos_ids,
    }, gold)


def entropy(logits: torch.Tensor) -> float:
    logp = torch.log_softmax(logits.float(), dim=-1)
    return float(-(logp.exp() * logp).sum().item())


def attention_at_landmark(engine: LatentEngine, embedding: torch.Tensor,
                          cache: DynamicCache, length: int) -> tuple:
    queries: list[torch.Tensor] = []
    rotary: list[tuple[torch.Tensor, torch.Tensor]] = []
    model = engine.model.model
    handles = [
        layer.self_attn.q_proj.register_forward_hook(
            lambda module, args, out: queries.append(out.detach())
        )
        for layer in model.layers
    ]
    handles.append(model.rotary_emb.register_forward_hook(
        lambda module, args, out: rotary.append(out)
    ))
    try:
        hidden, logits, cache, _ = engine._forward(
            inputs_embeds=embedding, cache=cache, attention_length=length,
        )
    finally:
        for handle in handles:
            handle.remove()
    assert len(rotary) == 1 and len(queries) == len(model.layers) and cache.get_seq_length() == length
    cos, sin = rotary[0]
    layer_entropy = []
    for layer, raw_q, rotated_k in zip(model.layers, queries, cache.key_cache, strict=True):
        attn = layer.self_attn
        q = raw_q.view(1, 1, -1, attn.head_dim).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        keys = repeat_kv(rotated_k, attn.num_key_value_groups)
        logp = torch.log_softmax((q.float() @ keys.float().transpose(-1, -2)) * attn.scaling, dim=-1)
        layer_entropy.append(-(logp.exp() * logp).sum(dim=-1).mean())
    normalized_h = float(torch.stack(layer_entropy).mean().item() / math.log(length))
    if not math.isfinite(normalized_h) or not 0 <= normalized_h <= 1.000001:
        raise ValueError(f"Unexpected normalized attention entropy: {normalized_h}")
    return hidden, logits, cache, normalized_h


def geometry(hidden_states: Sequence[torch.Tensor]) -> tuple[float, float]:
    h1, h2, h3 = (state.float().view(-1) for state in hidden_states[-3:])
    cosine = F.cosine_similarity(h3, h2, dim=0).item()
    direction_cosine = F.cosine_similarity(h3 - h2, h2 - h1, dim=0).clamp(-1, 1).item()
    return float(cosine), math.acos(direction_cosine)


def measure(engine: LatentEngine, sample: dict) -> dict:
    engine.seed_all(sample["seed"])
    prompt = engine.build_prompt(sample["problem"])
    p = prompt.shape[1]
    hidden, logits, cache, _ = engine._forward(input_ids=prompt, attention_length=p)
    recent = [hidden]
    top1_ids: list[int] = []
    features = None
    attention_entropy = None
    consecutive = 0
    trigger = None
    end = False

    for t in range(MAX_LATENT + 1):
        top1 = int(logits.argmax().item())
        end = t < MAX_LATENT and top1 == engine.end_think_id
        raw_entropy = entropy(logits)
        if t == LANDMARK:
            cosine, curvature = geometry(recent)
            features = {
                "cosine": cosine, "curvature": curvature,
                "token_entropy": raw_entropy, "attention_entropy": attention_entropy,
            }
        if end or t == MAX_LATENT:
            break

        adj = None if len(recent) < 2 else float(F.cosine_similarity(
            hidden.float().view(-1), recent[-2].float().view(-1), dim=0
        ).item())
        consecutive = consecutive + 1 if adj is not None and adj > 0.995 and raw_entropy < 0.2 else 0
        if consecutive == 3 and trigger is None:
            trigger = t
        top1_ids.append(top1)
        embedding, *_ = engine._latent_embedding(logits, SETTINGS)
        if t + 1 == LANDMARK:
            hidden, logits, cache, attention_entropy = attention_at_landmark(
                engine, embedding.unsqueeze(1), cache, p + t + 1,
            )
        else:
            hidden, logits, cache, _ = engine._forward(
                inputs_embeds=embedding.unsqueeze(1), cache=cache, attention_length=p + t + 1,
            )
        recent = [*recent[-2:], hidden]

    assert cache.get_seq_length() == p + t
    assert len(top1_ids) == t and (features is not None) == (t >= LANDMARK)
    gold = sample["gold"]
    at_zero = readout(engine, cache, p, gold)
    at_final = readout(engine, cache, p + t, gold) if t else at_zero
    middle = []
    degradation = "none"
    if not at_final["strict_correct"]:
        if at_zero["strict_correct"]:
            degradation = "type1"
        else:
            for k in range(1, t):
                out = readout(engine, cache, p + k, gold)
                middle.append({"step": k, **out})
                if out["strict_correct"]:
                    degradation = "type2"
                    break
    return {
        "problem_id": sample["problem_id"], "dataset": sample["dataset"], "seed": sample["seed"],
        "index": sample["index"], "gold": gold, "prompt_length": p, "latent_steps": t,
        "natural_end": end, "latent_truncated": not end, "stall_trigger": trigger,
        "landmark": LANDMARK, "features": features, "t0": at_zero, "final": at_final,
        "middle": middle, "degradation": degradation, "latent_top1_ids": top1_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, help="Run one frozen question in a separate output")
    parser.add_argument("--indices", type=str, help="Disjoint explicit partition of original frozen indices")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("require 0 <= shard < shards")
    if args.index is not None and args.output is None:
        parser.error("--index requires an explicit, separate --output")
    if args.indices is not None and (args.output is None or args.index is not None):
        parser.error("--indices requires --output and cannot be used with --index")
    samples = rows(MANIFEST)
    if len(samples) != 300 or len({s["problem_id"] for s in samples}) != 300:
        raise ValueError("Missing or invalid frozen manifest")
    output = args.output or HERE / "outputs" / f"census-{args.model}-{args.shard}.jsonl"
    if args.indices is not None:
        indexes = [int(index) for index in args.indices.split(",")]
        if len(indexes) != len(set(indexes)) or not set(indexes) <= {s["index"] for s in samples}:
            parser.error("invalid or duplicate frozen index")
        chosen = set(indexes)
        eligible = [r for r in samples if r["index"] in chosen]
    elif args.index is not None:
        eligible = [r for r in samples if r["index"] == args.index]
    else:
        eligible = [r for r in samples if r["index"] % args.shards == args.shard]
    previous = rows(output)
    done = {(row["problem_id"], row["model"], row["seed"]) for row in previous}
    valid = {(row["problem_id"], args.model, row["seed"]) for row in eligible}
    if len(done) != len(previous) or done - valid:
        raise ValueError(f"Existing records are incompatible with shard: {output}")
    pending = [row for row in eligible if (row["problem_id"], args.model, row["seed"]) not in done]
    if not pending:
        print(f"Complete {args.model} shard {args.shard}: {len(previous)} records", flush=True)
        return
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)
    engine = LatentEngine(ROOT / "models" / MODELS[args.model], device="cuda:0", dtype="bfloat16")
    try:
        with torch.inference_mode():
            for row in pending:
                result = measure(engine, row)
                append_jsonl(output, {**result, "model": args.model})
                print(f"{args.model} {result['index']} {result['problem_id']} "
                      f"latent={result['latent_steps']} checked={len(result['middle'])} "
                      f"type={result['degradation']}", flush=True)
        print(f"peak_reserved_bytes={torch.cuda.max_memory_reserved(0)}", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
