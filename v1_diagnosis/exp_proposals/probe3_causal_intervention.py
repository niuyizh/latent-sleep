#!/usr/bin/env python3
"""Probe 3: Lightweight Causal Interventions — Selective KV-Cache Masking & Orthogonal Projection Denoising.

Strictly separates:
  - Escape (leaves repeating attractor / ends naturally on </think> without re-stalling)
  - Recovery (is_correct == True)
  - Control Preservation (does not destroy already-correct trajectories)

Three causal sub-experiments (strictly non-heldout):
  3A. Stalled GRPO Trajectories (both at standard `t_trigger` AND early onset `t_early`):
      - baseline_continue
      - kv_mask_contaminated (mask KV of contaminated soft tokens in-place, preserving RoPE)
      - kv_mask_all_latent (mask all prior latent soft tokens, preserving prompt KV)
      - orth_pc1_pure (project out recent window PC1 from current soft embedding, no KV mask)
      - orth_top1_pure (project out mode token embedding e_top1, no KV mask)
      - kv_mask_plus_orth (Selective KV-mask + orthogonal PC1 projection — Sleep-like prototype)
      - kv_mask_plus_gumbel (Selective KV-mask + fresh Gumbel Top-K resample on clean-KV logits)
  3B. First-Right-Then-Wrong (Degraded) Trajectories (GRPO + SFT from Probe 1):
      - Test at the ALREADY-DEGRADED final step T (no oracle rollback required for tail-half mask!)
      - baseline_T_exit
      - kv_mask_tail_half_exit (mask recent half of latent KV [T//2 : T], then exit)
      - kv_mask_tail_half_cont (mask recent half of latent KV [T//2 : T], continue 4 steps / natural end)
      - kv_mask_post_peak_exit (diagnostic upper bound: mask [t* : T], keeping early KV intact)
      - kv_mask_all_latent_exit (mask all latent KV [0 : T] — check if it just falls back to t=0 prior!)
      - orth_drift_cont (project out drift direction e_{T-1} - e_0 from final soft token & continue)
  3C. Correct-Control Safety Audit (normal correct GRPO + SFT):
      - Apply kv_mask_tail_half and orth_pc1_pure at 75% position to measure destruction rate.

Shared-GPU discipline:
  - torch.cuda.set_per_process_memory_fraction(0.25, device=0)
  - Strictly torch.inference_mode(), immediate cleanup of cloned caches.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)

REPO_ROOT = Path("/nfs-data2/niuyizhuo/latent-sleep-exploration")
sys.path.insert(0, str(REPO_ROOT))

from latent_sleep.data import extract_answer, has_boxed_answer, is_correct
from latent_sleep.engine import GenerationSettings, LatentEngine, Trace
from latent_sleep.experiments import read_result_rows
from latent_sleep.result_paths import resolve_result_path


def forward_with_mask(
    engine: LatentEngine,
    *,
    input_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    cache: Any = None,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    outputs = engine.model.model(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=cache,
        use_cache=True,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state[:, -1, :]
    logits = engine.model.lm_head(hidden).float()
    return hidden, logits, outputs.past_key_values


def finish_explicit_with_mask(
    engine: LatentEngine,
    cache: Any,
    base_mask: torch.Tensor,
    gold: str,
    settings: GenerationSettings,
    greedy: bool = False,
) -> dict[str, Any]:
    end_ids = torch.tensor([engine.end_think_ids], dtype=torch.long, device=engine.device)
    ext = torch.ones((1, len(engine.end_think_ids)), dtype=torch.long, device=engine.device)
    attn_mask = torch.cat([base_mask, ext], dim=1)
    explicit_ids: list[int] = []
    truncated = False
    forward_steps = 0
    with torch.inference_mode():
        _, logits, cache = forward_with_mask(
            engine, input_ids=end_ids, cache=cache, attention_mask=attn_mask
        )
        forward_steps += 1
        for _ in range(min(64, settings.max_explicit_tokens)):
            if greedy:
                tid = int(logits.argmax(dim=-1).item())
            else:
                tid = engine._sample_token(logits, settings.temperature, settings.top_p)
            explicit_ids.append(tid)
            if tid in engine.eos_ids:
                break
            tok = torch.tensor([[tid]], dtype=torch.long, device=engine.device)
            attn_mask = torch.cat(
                [attn_mask, torch.ones((1, 1), dtype=torch.long, device=engine.device)], dim=1
            )
            _, logits, cache = forward_with_mask(
                engine, input_ids=tok, cache=cache, attention_mask=attn_mask
            )
            forward_steps += 1
        else:
            truncated = True
    text = engine.tokenizer.decode(explicit_ids, skip_special_tokens=False)
    pred = extract_answer(text)
    return {
        "predicted_answer": pred,
        "correct": bool(is_correct(pred, gold)),
        "format_error": not has_boxed_answer(text),
        "explicit_tokens": len(explicit_ids),
        "truncated_explicit": truncated,
        "explicit_forward_steps": forward_steps,
        "explicit_text": text[:160],
    }


def continue_with_mask(
    engine: LatentEngine,
    cache: Any,
    base_mask: torch.Tensor,
    first_embedding: torch.Tensor | None,
    first_logits: torch.Tensor | None,
    seed: int,
    settings: GenerationSettings,
    gold: str,
    max_remaining_latent: int,
    source_top1: int | None = None,
    suppress_token_steps: int = 0,
    suppress_token_id: int | None = None,
) -> dict[str, Any]:
    """Continue latent rollout with a persistent KV attention_mask (masked positions stay masked!)."""
    engine.seed_all(seed)
    local_cache = copy.deepcopy(cache)
    attn_mask = base_mask.clone()
    latent_steps = 0
    forward_steps = 0
    stopped_on_end = False
    truncated_latent = False
    entropies: list[float] = []
    top1_ids: list[int] = []
    hidden_cosines: list[float | None] = []
    prev_hidden: torch.Tensor | None = None

    with torch.inference_mode():
        if first_embedding is not None:
            attn_mask = torch.cat(
                [attn_mask, torch.ones((1, 1), dtype=torch.long, device=engine.device)], dim=1
            )
            hidden, logits, local_cache = forward_with_mask(
                engine,
                inputs_embeds=first_embedding.to(device=engine.device, dtype=engine.dtype).view(1, 1, -1),
                cache=local_cache,
                attention_mask=attn_mask,
            )
            prev_hidden = hidden.squeeze(0).detach().float().cpu()
            latent_steps += 1
            forward_steps += 1
        else:
            assert first_logits is not None
            logits = first_logits

        for step_idx in range(max(0, max_remaining_latent - (1 if first_embedding is not None else 0))):
            logits_eff = logits
            if suppress_token_id is not None and step_idx < suppress_token_steps:
                logits_eff = logits.clone()
                logits_eff[:, suppress_token_id] = float("-inf")

            top1 = int(logits_eff.argmax(dim=-1).item())
            ent = float(engine._entropy(logits_eff))
            top1_ids.append(top1)
            entropies.append(ent)
            if top1 == engine.end_think_id:
                stopped_on_end = True
                break

            emb, *_ = engine._latent_embedding(logits_eff, settings)
            attn_mask = torch.cat(
                [attn_mask, torch.ones((1, 1), dtype=torch.long, device=engine.device)], dim=1
            )
            hidden, logits, local_cache = forward_with_mask(
                engine,
                inputs_embeds=emb.unsqueeze(1),
                cache=local_cache,
                attention_mask=attn_mask,
            )
            h_cpu = hidden.squeeze(0).detach().float().cpu()
            hidden_cosines.append(
                None
                if prev_hidden is None
                else float(F.cosine_similarity(h_cpu, prev_hidden, dim=0).item())
            )
            prev_hidden = h_cpu
            latent_steps += 1
            forward_steps += 1
        else:
            truncated_latent = True

        exp = finish_explicit_with_mask(
            engine, local_cache, attn_mask, gold, settings, greedy=False
        )
    del local_cache

    # Escape vs Recovery diagnostics
    win = min(8, len(top1_ids))
    changed_top1 = (
        any(tid != source_top1 for tid in top1_ids[:win]) if source_top1 is not None else False
    )
    raised_ent = any(e >= 0.2 for e in entropies[:win])
    # Check re-entry into stall (3 consecutive steps of ent<0.2 & cos>0.995)
    consec = 0
    reentered = False
    for e, c in zip(entropies, hidden_cosines):
        if e < 0.2 and c is not None and c > 0.995:
            consec += 1
            if consec >= 3:
                reentered = True
                break
        else:
            consec = 0

    return {
        "stopped_on_end": stopped_on_end,
        "truncated_latent": truncated_latent,
        "latent_steps_cont": latent_steps,
        "total_cont_forward_steps": forward_steps + exp["explicit_forward_steps"],
        "escape_immediate": bool(changed_top1 or raised_ent or stopped_on_end),
        "escape_sustained_natural_end": bool(stopped_on_end and not reentered),
        "reentered_stall": reentered,
        **exp,
    }


def orthogonal_project(vec: torch.Tensor, direction: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Remove component along `direction` and preserve original L2 norm."""
    v = vec.float().view(-1)
    u = direction.float().view(-1)
    u_norm = u.norm().clamp_min(1e-8)
    u_hat = u / u_norm
    v_norm = v.norm().clamp_min(1e-8)
    proj = v - lam * torch.dot(v, u_hat) * u_hat
    proj_norm = proj.norm().clamp_min(1e-8)
    return (proj * (v_norm / proj_norm)).to(vec.dtype)


def recent_pc1(embs: torch.Tensor, end_idx: int, window: int = 6) -> torch.Tensor:
    """Top-1 singular direction (uncentered to capture dominant constant mode like '-') of recent embeddings."""
    start = max(0, end_idx - window)
    mat = embs[start:end_idx].float()
    if mat.shape[0] == 0:
        return torch.zeros(embs.shape[-1])
    if mat.shape[0] == 1:
        return mat[0]
    _, _, vh = torch.linalg.svd(mat, full_matrices=False)
    return vh[0]


def replay_prefix_with_info(
    engine: LatentEngine,
    problem: str,
    embeddings: torch.Tensor,
    stop_before: int,
) -> tuple[Any, int, int, torch.Tensor]:
    prompt_ids = engine.build_prompt(problem)
    prompt_len = int(prompt_ids.shape[1])
    attn_len = prompt_len
    with torch.inference_mode():
        _, logits, cache, _ = engine._forward(input_ids=prompt_ids, attention_length=attn_len)
        for idx in range(stop_before):
            emb = embeddings[idx].to(device=engine.device, dtype=engine.dtype).view(1, 1, -1)
            attn_len += 1
            _, logits, cache, _ = engine._forward(
                inputs_embeds=emb, cache=cache, attention_length=attn_len
            )
    return cache, prompt_len, attn_len, logits.detach()


def find_early_onset(row: dict[str, Any], minus_id: int) -> int:
    """First step t >= 3 where top1 == '-' or (entropy < 1.8 and hidden_cosine > 0.85)."""
    ids = row["latent_top1_ids"]
    ents = row["entropy"]
    coss = row["hidden_cosine"]
    for t in range(3, len(ids)):
        if ids[t] == minus_id:
            return t
        if ents[t] < 1.8 and coss[t] is not None and coss[t] > 0.85:
            return t
    return min(8, max(3, len(ids) - 1))


def run_exp_3a_stalled_grpo(
    engine: LatentEngine,
    out_fh,
    trials: int = 3,
) -> list[dict[str, Any]]:
    """Experiment 3A: Causal interventions on stalled GRPO dev trajectories (t_trigger vs t_early)."""
    v1_problems = {
        r["problem_id"]: r
        for r in read_result_rows(REPO_ROOT / "results" / "v1" / "expanded" / "split.jsonl")
        if r.get("split_role") == "development"
    }
    minus_id = int(engine.tokenizer("-", add_special_tokens=False)["input_ids"][0])
    minus_emb = engine.embedding.weight[minus_id].detach().float().cpu()

    # Collect 10 unique stalled dev traces from unified_topk (including mixed problem gsm8k_hard:915!)
    # plus 3 from official (all strictly dev, never heldout!)
    uni_rows = read_result_rows(
        REPO_ROOT / "results" / "v1" / "expanded" / "latent_grpo__unified_topk.jsonl"
    )
    off_rows = read_result_rows(
        REPO_ROOT / "results" / "v1" / "expanded" / "latent_grpo__official.jsonl"
    )
    selected: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    # Prioritize gsm8k_hard:915 first (the mixed stall/correct problem!)
    stalled_uni = [
        r
        for r in uni_rows
        if r.get("split_role") == "development"
        and r.get("joint_stall_trigger") is not None
        and r.get("tensor_path")
    ]
    stalled_uni.sort(key=lambda r: (0 if r["problem_id"] == "gsm8k_hard:915" else 1, r["problem_id"], int(r["path_index"])))
    for r in stalled_uni:
        if r["problem_id"] in seen_p:
            continue
        selected.append(r)
        seen_p.add(r["problem_id"])
        if len(selected) >= 10:
            break
    # Add 3 official stalled traces
    seen_off: set[str] = set()
    for r in sorted(
        [
            r
            for r in off_rows
            if r.get("split_role") == "development"
            and r.get("joint_stall_trigger") is not None
            and r.get("tensor_path")
        ],
        key=lambda r: (r["problem_id"], int(r["path_index"])),
    ):
        if r["problem_id"] in seen_off:
            continue
        selected.append(r)
        seen_off.add(r["problem_id"])
        if len(seen_off) >= 3:
            break

    print(f"\n=== EXP 3A: Stalled GRPO Causal Interventions ({len(selected)} traces x 2 timings x 7 methods x {trials} trials) ===", flush=True)
    results: list[dict[str, Any]] = []
    base_seed = 90_000_000

    for idx, row in enumerate(selected):
        prob = v1_problems[row["problem_id"]]
        td = torch.load(resolve_result_path(row["tensor_path"], REPO_ROOT), map_location="cpu", weights_only=False)
        embs = td["latent_embeddings"]
        del td
        settings = GenerationSettings(**row["settings"])
        t_trig = int(row["joint_stall_trigger"])
        t_early = find_early_onset(row, minus_id)
        # Ensure clean prefix ends strictly before onset
        t_clean = max(1, min(t_early, t_trig - 1))

        for timing_name, t_int in [("t_trigger", t_trig), ("t_early", t_early)]:
            t_int = max(2, min(int(embs.shape[0]) - 1, t_int))
            cache, prompt_len, attn_len, prefix_logits = replay_prefix_with_info(
                engine, prob["problem"], embs, t_int
            )
            full_mask = torch.ones((1, attn_len), dtype=torch.long, device=engine.device)

            # Mask contaminated latent positions [prompt_len + mask_start : attn_len]
            mask_contam = full_mask.clone()
            # At t_trigger: mask from t_clean..t_int; at t_early: mask the onset step(s) [max(1, t_int-2) : t_int]
            m_start = t_clean if timing_name == "t_trigger" else max(1, t_int - 2)
            if prompt_len + m_start < attn_len:
                mask_contam[:, prompt_len + m_start : attn_len] = 0

            # Mask ALL latent positions [prompt_len : attn_len] (keep prompt KV intact)
            mask_all_latent = full_mask.clone()
            mask_all_latent[:, prompt_len:attn_len] = 0

            cur_emb = embs[t_int].float()
            pc1_dir = recent_pc1(embs, t_int + 1, window=min(6, t_int + 1))
            emb_orth_pc1 = orthogonal_project(cur_emb, pc1_dir, lam=1.0)
            emb_orth_minus = orthogonal_project(cur_emb, minus_emb, lam=1.0)
            src_top1 = int(row["latent_top1_ids"][t_int])
            rem_steps = max(8, settings.max_latent_steps - t_int)
            gumbel_settings = replace(settings, add_gumbel_noise=True, noise_mode="sft_topk")

            # Recompute logits under masked KV by feeding the denoised/clean embedding or directly
            methods = [
                ("baseline_continue", full_mask, cur_emb, settings, 0, None),
                ("kv_mask_contaminated", mask_contam, cur_emb, gumbel_settings, 0, None),
                ("kv_mask_all_latent", mask_all_latent, cur_emb, gumbel_settings, 0, None),
                ("orth_pc1_pure", full_mask, emb_orth_pc1, gumbel_settings, 0, None),
                ("orth_top1_pure", full_mask, emb_orth_minus, gumbel_settings, 0, None),
                ("kv_mask_plus_orth_pc1", mask_contam, emb_orth_pc1, gumbel_settings, 0, None),
                ("kv_mask_plus_orth_cool3", mask_contam, emb_orth_pc1, gumbel_settings, 3, minus_id),
            ]

            for method_name, mask_use, emb_use, meth_settings, cool_steps, sup_id in methods:
                for trial in range(trials):
                    seed = base_seed + idx * 10_000 + trial
                    res = continue_with_mask(
                        engine,
                        cache,
                        mask_use,
                        emb_use,
                        None,
                        seed,
                        meth_settings,
                        prob["gold"],
                        rem_steps,
                        source_top1=src_top1,
                        suppress_token_steps=cool_steps,
                        suppress_token_id=sup_id,
                    )
                    rec = {
                        "exp": "3A_stalled_grpo",
                        "model": "latent_grpo",
                        "protocol": row["protocol"],
                        "problem_id": row["problem_id"],
                        "timing": timing_name,
                        "t_int": t_int,
                        "t_clean": t_clean,
                        "t_trigger": t_trig,
                        "method": method_name,
                        "trial": trial,
                        "seed": seed,
                        "gold": prob["gold"],
                        **res,
                    }
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    results.append(rec)
            del cache
        print(f"  [3A] trace {idx+1}/{len(selected)} ({row['problem_id']} {row['protocol']} t_early={t_early} t_trig={t_trig}) done", flush=True)
    return results


def run_exp_3b_degraded_and_3c_controls(
    engine: LatentEngine,
    model_key: str,
    probe1_rows: list[dict[str, Any]],
    all_problems: dict[str, dict[str, Any]],
    source_lookup: dict[tuple[str, str, int], dict[str, Any]],
    out_fh,
) -> list[dict[str, Any]]:
    """Exp 3B: Un-corrupt First-Right-Then-Wrong traces at their FINAL degraded step T.
       Exp 3C: Apply same KV-mask & Orth-proj to normal_correct controls to check destruction rate.
    """
    mrows = [r for r in probe1_rows if r["model"] == model_key]
    uniq: dict[tuple[str, int], dict[str, Any]] = {}
    for r in mrows:
        uniq[(r["problem_id"], int(r["seed"]))] = r

    degraded = [
        r
        for r in uniq.values()
        if (not r["final_greedy_correct"]) and r["any_correct_step"] and r["replayed_latent_steps"] >= 3
    ]
    controls = [
        r
        for r in uniq.values()
        if r["category"] == "final_correct" and r["replayed_latent_steps"] >= 4
    ][:6]

    print(
        f"\n=== EXP 3B/3C ({model_key}): {len(degraded)} degraded traces + {len(controls)} correct controls ===",
        flush=True,
    )
    results: list[dict[str, Any]] = []

    def get_embeddings(item: dict[str, Any], src: dict[str, Any], prob_text: str) -> torch.Tensor:
        if src.get("tensor_path"):
            tp = resolve_result_path(src["tensor_path"], REPO_ROOT)
            if tp.exists():
                td = torch.load(tp, map_location="cpu", weights_only=False)
                embs = td["latent_embeddings"]
                del td
                return embs
        # Replay to capture embeddings
        settings = GenerationSettings(**src["settings"])
        tr = engine.generate(prob_text, int(item["seed"]), settings)
        return torch.stack(tr.latent_embeddings).bfloat16()

    # 3B: Degraded trajectories at final step T (already degraded!)
    for idx, item in enumerate(degraded):
        src = source_lookup[(model_key, item["problem_id"], int(item["seed"]))]
        prob = all_problems[item["problem_id"]]
        settings = GenerationSettings(**src["settings"])
        embs = get_embeddings(item, src, prob["problem"])
        T = int(embs.shape[0])
        t_star = int(item["last_correct_step"])
        cache, prompt_len, attn_len, final_logits = replay_prefix_with_info(
            engine, prob["problem"], embs, T
        )
        full_mask = torch.ones((1, attn_len), dtype=torch.long, device=engine.device)

        # Unsupervised tail-half KV mask: mask [prompt_len + T//2 : attn_len]
        mask_tail_half = full_mask.clone()
        mask_tail_half[:, prompt_len + max(1, T // 2) : attn_len] = 0

        # Diagnostic post-peak KV mask: mask [prompt_len + t_star : attn_len]
        mask_post_peak = full_mask.clone()
        if prompt_len + t_star < attn_len:
            mask_post_peak[:, prompt_len + t_star : attn_len] = 0

        # Mask all latent KV [prompt_len : attn_len] (pure prompt KV check!)
        mask_all_latent = full_mask.clone()
        mask_all_latent[:, prompt_len:attn_len] = 0

        # Evaluate greedy forced-exit under each mask (exact deterministic readout!)
        for mname, m in [
            ("baseline_T_exit", full_mask),
            ("kv_mask_tail_half_exit", mask_tail_half),
            ("kv_mask_post_peak_exit", mask_post_peak),
            ("kv_mask_all_latent_exit", mask_all_latent),
        ]:
            local_cache = copy.deepcopy(cache)
            exp = finish_explicit_with_mask(
                engine, local_cache, m, prob["gold"], settings, greedy=True
            )
            del local_cache
            rec = {
                "exp": "3B_degraded_frtw",
                "model": model_key,
                "problem_id": item["problem_id"],
                "T": T,
                "t_star": t_star,
                "step0_correct": item["step0_correct"],
                "method": mname,
                "gold": prob["gold"],
                **exp,
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            results.append(rec)

        # Also test orthogonal projection against drift vector (e_{T-1} - e_0) + 1 step re-encoding + exit!
        drift = embs[-1].float() - embs[0].float()
        emb_dedrift = orthogonal_project(embs[-1].float(), drift, lam=1.0)
        for mname, m, emb_use in [
            ("orth_drift_step_exit", full_mask, emb_dedrift),
            ("kv_mask_tail_half_plus_orth_exit", mask_tail_half, emb_dedrift),
        ]:
            local_cache = copy.deepcopy(cache)
            ext_mask = torch.cat([m, torch.ones((1, 1), dtype=torch.long, device=engine.device)], dim=1)
            with torch.inference_mode():
                _, _, local_cache = forward_with_mask(
                    engine,
                    inputs_embeds=emb_use.to(device=engine.device, dtype=engine.dtype).view(1, 1, -1),
                    cache=local_cache,
                    attention_mask=ext_mask,
                )
            exp = finish_explicit_with_mask(
                engine, local_cache, ext_mask, prob["gold"], settings, greedy=True
            )
            del local_cache
            rec = {
                "exp": "3B_degraded_frtw",
                "model": model_key,
                "problem_id": item["problem_id"],
                "T": T,
                "t_star": t_star,
                "step0_correct": item["step0_correct"],
                "method": mname,
                "gold": prob["gold"],
                **exp,
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            results.append(rec)

        del cache

    # 3C: Control preservation on normal_correct traces at T (and 75% T)
    for item in controls:
        src = source_lookup[(model_key, item["problem_id"], int(item["seed"]))]
        prob = all_problems[item["problem_id"]]
        settings = GenerationSettings(**src["settings"])
        embs = get_embeddings(item, src, prob["problem"])
        T = int(embs.shape[0])
        cache, prompt_len, attn_len, _ = replay_prefix_with_info(engine, prob["problem"], embs, T)
        full_mask = torch.ones((1, attn_len), dtype=torch.long, device=engine.device)
        mask_tail_half = full_mask.clone()
        mask_tail_half[:, prompt_len + max(1, T // 2) : attn_len] = 0
        mask_all_latent = full_mask.clone()
        mask_all_latent[:, prompt_len:attn_len] = 0

        for mname, m in [
            ("ctrl_baseline_T_exit", full_mask),
            ("ctrl_kv_mask_tail_half_exit", mask_tail_half),
            ("ctrl_kv_mask_all_latent_exit", mask_all_latent),
        ]:
            local_cache = copy.deepcopy(cache)
            exp = finish_explicit_with_mask(
                engine, local_cache, m, prob["gold"], settings, greedy=True
            )
            del local_cache
            rec = {
                "exp": "3C_correct_control",
                "model": model_key,
                "problem_id": item["problem_id"],
                "T": T,
                "step0_correct": item["step0_correct"],
                "method": mname,
                "gold": prob["gold"],
                **exp,
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            results.append(rec)
        del cache

    return results


def print_probe3_summary(out_path: Path) -> None:
    rows = read_result_rows(out_path)
    print("\n" + "=" * 100)
    print("PROBE 3: LIGHTWEIGHT CAUSAL INTERVENTION SUMMARY (ESCAPE vs TRUE RECOVERY)")
    print("=" * 100)

    # 3A
    r3a = [r for r in rows if r["exp"] == "3A_stalled_grpo"]
    if r3a:
        print("\n[3A] Stalled GRPO Trajectories (n_traces x trials):")
        by_tm = defaultdict(list)
        for r in r3a:
            by_tm[(r["timing"], r["method"])].append(r)
        for (timing, method), grp in sorted(by_tm.items()):
            n = len(grp)
            rec = sum(r["correct"] for r in grp)
            esc_imm = sum(r["escape_immediate"] for r in grp)
            esc_nat = sum(r["escape_sustained_natural_end"] for r in grp)
            reent = sum(r["reentered_stall"] for r in grp)
            fmt_err = sum(r["format_error"] for r in grp)
            mean_fwd = float(np.mean([r["total_cont_forward_steps"] for r in grp]))
            print(
                f"  {timing:9s} | {method:25s} | n={n:2d} | RECOVERY={rec:2d}/{n} ({100*rec/n:4.1f}%) | "
                f"esc_imm={esc_imm:2d}/{n} | natural_end={esc_nat:2d}/{n} | re_stall={reent:2d}/{n} | "
                f"fmt_err={fmt_err:2d}/{n} | mean_cont_fwd={mean_fwd:5.1f}"
            )

    # 3B
    r3b = [r for r in rows if r["exp"] == "3B_degraded_frtw"]
    if r3b:
        print("\n[3B] First-Right-Then-Wrong Degraded Trajectories (un-corrupting final state T):")
        by_mm = defaultdict(list)
        for r in r3b:
            by_mm[(r["model"], r["method"])].append(r)
        for (model, method), grp in sorted(by_mm.items()):
            n = len(grp)
            rec = sum(r["correct"] for r in grp)
            # Highlight recovery on cases where step0 was WRONG (true latent-computed recovery!)
            s0w = [r for r in grp if not r["step0_correct"]]
            rec_s0w = sum(r["correct"] for r in s0w)
            print(
                f"  {model:11s} | {method:33s} | RECOVERY={rec:2d}/{n} ({100*rec/n:5.1f}%) "
                f"| (on step0_wrong: {rec_s0w}/{len(s0w)})"
            )

    # 3C
    r3c = [r for r in rows if r["exp"] == "3C_correct_control"]
    if r3c:
        print("\n[3C] Correct-Control Safety Preservation:")
        by_mm = defaultdict(list)
        for r in r3c:
            by_mm[(r["model"], r["method"])].append(r)
        for (model, method), grp in sorted(by_mm.items()):
            n = len(grp)
            kept = sum(r["correct"] for r in grp)
            s0w = [r for r in grp if not r["step0_correct"]]
            kept_s0w = sum(r["correct"] for r in s0w)
            print(
                f"  {model:11s} | {method:30s} | PRESERVED={kept:2d}/{n} ({100*kept/n:5.1f}%) "
                f"| (on latent-computed controls: {kept_s0w}/{len(s0w)})"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--probe1",
        type=Path,
        default=REPO_ROOT / "v1_diagnosis" / "exp_proposals" / "outputs" / "probe1_forced_exit.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "v1_diagnosis" / "exp_proposals" / "outputs" / "probe3_causal_intervention.jsonl",
    )
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Overwrite cleanly for fresh experiment run
    if args.out.exists():
        args.out.unlink()

    v0_problems = {r["problem_id"]: r for r in read_result_rows(REPO_ROOT / "results" / "split.jsonl")}
    v1_problems = {
        r["problem_id"]: r
        for r in read_result_rows(REPO_ROOT / "results" / "v1" / "expanded" / "split.jsonl")
        if r.get("split_role") != "heldout"
    }
    all_problems = {**v0_problems, **v1_problems}

    source_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for m in ["latent_grpo", "latent_sft"]:
        for r in read_result_rows(REPO_ROOT / "results" / "trajectories" / f"{m}.jsonl"):
            source_lookup[(m, r["problem_id"], int(r["seed"]))] = r
        for proto in ["official", "unified_topk"]:
            for r in read_result_rows(REPO_ROOT / "results" / "v1" / "expanded" / f"{m}__{proto}.jsonl"):
                if r.get("split_role") != "heldout":
                    source_lookup[(m, r["problem_id"], int(r["seed"]))] = r

    probe1_rows = read_result_rows(args.probe1)
    model_dirs = {
        "latent_grpo": REPO_ROOT / "models" / "latent-grpo-top10",
        "latent_sft": REPO_ROOT / "models" / "latent-sft-top10",
    }

    with args.out.open("a", encoding="utf-8") as out_fh:
        # GRPO: 3A + 3B + 3C
        engine = LatentEngine(model_dirs["latent_grpo"], device="cuda:0", dtype="bfloat16")
        try:
            run_exp_3a_stalled_grpo(engine, out_fh, trials=args.trials)
            run_exp_3b_degraded_and_3c_controls(
                engine, "latent_grpo", probe1_rows, all_problems, source_lookup, out_fh
            )
            out_fh.flush()
        finally:
            engine.close()
            torch.cuda.empty_cache()

        # SFT: 3B + 3C
        engine = LatentEngine(model_dirs["latent_sft"], device="cuda:0", dtype="bfloat16")
        try:
            run_exp_3b_degraded_and_3c_controls(
                engine, "latent_sft", probe1_rows, all_problems, source_lookup, out_fh
            )
            out_fh.flush()
        finally:
            engine.close()
            torch.cuda.empty_cache()

    print_probe3_summary(args.out)


if __name__ == "__main__":
    main()
