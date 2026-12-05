#!/usr/bin/env python3
"""Clean Protocol-Exact Exp 3B (FRTW Un-corruption) & Exp 3C (Correct Controls) on GPU 5.

Fixes protocol-key lookup (exact match on (model, protocol, problem_id, seed)) and adds
a direct ablation comparing:
  - In-place KV-mask (attention_mask=0, RoPE positions preserved)
  - Prefix-slice rollback (actual KV truncation to T//2 or 0, RoPE positions reset)
to separate genuine KV-interference removal from RoPE position-shift effects.
"""
from __future__ import annotations

import copy
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)

REPO_ROOT = Path("/nfs-data2/niuyizhuo/latent-sleep-exploration")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "v1_diagnosis" / "exp_proposals"))

from latent_sleep.engine import GenerationSettings, LatentEngine
from latent_sleep.experiments import read_result_rows
from latent_sleep.result_paths import resolve_result_path
from probe3_causal_intervention import (
    finish_explicit_with_mask,
    forward_with_mask,
    orthogonal_project,
    replay_prefix_with_info,
)


def load_exact_sources() -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str, str, int], dict[str, Any]]]:
    v0_problems = {r["problem_id"]: r for r in read_result_rows(REPO_ROOT / "results" / "split.jsonl")}
    v1_problems = {
        r["problem_id"]: r
        for r in read_result_rows(REPO_ROOT / "results" / "v1" / "expanded" / "split.jsonl")
        if r.get("split_role") != "heldout"
    }
    all_problems = {**v0_problems, **v1_problems}

    source_lookup: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for m in ["latent_grpo", "latent_sft"]:
        for r in read_result_rows(REPO_ROOT / "results" / "trajectories" / f"{m}.jsonl"):
            source_lookup[(m, "v0_e1", r["problem_id"], int(r["seed"]))] = r
        for proto in ["official", "unified_topk"]:
            for r in read_result_rows(REPO_ROOT / "results" / "v1" / "expanded" / f"{m}__{proto}.jsonl"):
                if r.get("split_role") != "heldout":
                    source_lookup[(m, proto, r["problem_id"], int(r["seed"]))] = r
    return all_problems, source_lookup


def get_exact_embeddings(
    engine: LatentEngine, item: dict[str, Any], src: dict[str, Any], prob_text: str
) -> torch.Tensor:
    if src.get("tensor_path"):
        tp = resolve_result_path(src["tensor_path"], REPO_ROOT)
        if tp.exists():
            td = torch.load(tp, map_location="cpu", weights_only=False)
            embs = td["latent_embeddings"]
            del td
            return embs
    settings = GenerationSettings(**src["settings"])
    tr = engine.generate(prob_text, int(item["seed"]), settings)
    return torch.stack(tr.latent_embeddings).bfloat16()


def main() -> None:
    probe1_path = REPO_ROOT / "v1_diagnosis" / "exp_proposals" / "outputs" / "probe1_forced_exit.jsonl"
    out_path = REPO_ROOT / "v1_diagnosis" / "exp_proposals" / "outputs" / "probe3bc_degraded_controls.jsonl"
    if out_path.exists():
        out_path.unlink()

    all_problems, source_lookup = load_exact_sources()
    probe1_rows = read_result_rows(probe1_path)
    model_dirs = {
        "latent_grpo": REPO_ROOT / "models" / "latent-grpo-top10",
        "latent_sft": REPO_ROOT / "models" / "latent-sft-top10",
    }

    all_out: list[dict[str, Any]] = []
    with out_path.open("a", encoding="utf-8") as fh:
        for model_key in ["latent_grpo", "latent_sft"]:
            mrows = [r for r in probe1_rows if r["model"] == model_key]
            uniq: dict[tuple[str, str, int], dict[str, Any]] = {}
            for r in mrows:
                uniq[(r["protocol"], r["problem_id"], int(r["seed"]))] = r

            degraded = [
                r
                for r in uniq.values()
                if (not r["final_greedy_correct"]) and r["any_correct_step"] and r["replayed_latent_steps"] >= 3
            ]
            # Include both step0-right and latent-computed correct controls (prioritize latent-computed for SFT!)
            correct_all = [
                r
                for r in uniq.values()
                if r["category"] == "final_correct" and r["replayed_latent_steps"] >= 4
            ]
            correct_all.sort(key=lambda r: (0 if not r["step0_correct"] else 1, r["problem_id"]))
            controls = correct_all[:10]

            engine = LatentEngine(model_dirs[model_key], device="cuda:0", dtype="bfloat16")
            try:
                # 3B: Degraded FRTW
                for item in degraded:
                    src = source_lookup[(model_key, item["protocol"], item["problem_id"], int(item["seed"]))]
                    prob = all_problems[item["problem_id"]]
                    settings = GenerationSettings(**src["settings"])
                    embs = get_exact_embeddings(engine, item, src, prob["problem"])
                    T = int(embs.shape[0])
                    assert T == int(item["replayed_latent_steps"]), f"Length mismatch {T} vs {item['replayed_latent_steps']}"
                    t_star = int(item["last_correct_step"])
                    t_half = max(1, T // 2)

                    cache_T, prompt_len, attn_len, _ = replay_prefix_with_info(engine, prob["problem"], embs, T)
                    full_mask = torch.ones((1, attn_len), dtype=torch.long, device=engine.device)
                    mask_tail_half = full_mask.clone()
                    mask_tail_half[:, prompt_len + t_half : attn_len] = 0
                    mask_post_peak = full_mask.clone()
                    if prompt_len + t_star < attn_len:
                        mask_post_peak[:, prompt_len + t_star : attn_len] = 0
                    mask_all_latent = full_mask.clone()
                    mask_all_latent[:, prompt_len:attn_len] = 0

                    # Also true prefix replay at t_half and 0 (RoPE-matched rollback control!)
                    cache_half, _, len_half, _ = replay_prefix_with_info(engine, prob["problem"], embs, t_half)
                    mask_half_clean = torch.ones((1, len_half), dtype=torch.long, device=engine.device)
                    cache_0, _, len_0, _ = replay_prefix_with_info(engine, prob["problem"], embs, 0)
                    mask_0_clean = torch.ones((1, len_0), dtype=torch.long, device=engine.device)

                    eval_specs = [
                        ("baseline_T", cache_T, full_mask),
                        ("kv_mask_tail_half", cache_T, mask_tail_half),
                        ("slice_tail_half_rope", cache_half, mask_half_clean),
                        ("kv_mask_post_peak", cache_T, mask_post_peak),
                        ("kv_mask_all_latent", cache_T, mask_all_latent),
                        ("slice_step0_rope", cache_0, mask_0_clean),
                    ]
                    for mname, c_use, m_use in eval_specs:
                        lc = copy.deepcopy(c_use)
                        exp = finish_explicit_with_mask(engine, lc, m_use, prob["gold"], settings, greedy=True)
                        del lc
                        rec = {
                            "exp": "3B_degraded_frtw",
                            "model": model_key,
                            "protocol": item["protocol"],
                            "problem_id": item["problem_id"],
                            "T": T,
                            "t_star": t_star,
                            "step0_correct": item["step0_correct"],
                            "method": mname,
                            "gold": prob["gold"],
                            **exp,
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        all_out.append(rec)

                    # Orthogonal drift removal step
                    drift = embs[-1].float() - embs[0].float()
                    emb_dedrift = orthogonal_project(embs[-1].float(), drift, lam=1.0)
                    lc = copy.deepcopy(cache_T)
                    ext_mask = torch.cat([full_mask, torch.ones((1, 1), dtype=torch.long, device=engine.device)], dim=1)
                    with torch.inference_mode():
                        _, _, lc = forward_with_mask(
                            engine,
                            inputs_embeds=emb_dedrift.to(device=engine.device, dtype=engine.dtype).view(1, 1, -1),
                            cache=lc,
                            attention_mask=ext_mask,
                        )
                    exp = finish_explicit_with_mask(engine, lc, ext_mask, prob["gold"], settings, greedy=True)
                    del lc
                    rec = {
                        "exp": "3B_degraded_frtw",
                        "model": model_key,
                        "protocol": item["protocol"],
                        "problem_id": item["problem_id"],
                        "T": T,
                        "t_star": t_star,
                        "step0_correct": item["step0_correct"],
                        "method": "orth_drift_step",
                        "gold": prob["gold"],
                        **exp,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    all_out.append(rec)
                    del cache_T, cache_half, cache_0

                # 3C: Correct controls
                for item in controls:
                    src = source_lookup[(model_key, item["protocol"], item["problem_id"], int(item["seed"]))]
                    prob = all_problems[item["problem_id"]]
                    settings = GenerationSettings(**src["settings"])
                    embs = get_exact_embeddings(engine, item, src, prob["problem"])
                    T = int(embs.shape[0])
                    t_half = max(1, T // 2)
                    cache_T, prompt_len, attn_len, _ = replay_prefix_with_info(engine, prob["problem"], embs, T)
                    full_mask = torch.ones((1, attn_len), dtype=torch.long, device=engine.device)
                    mask_tail_half = full_mask.clone()
                    mask_tail_half[:, prompt_len + t_half : attn_len] = 0
                    mask_all_latent = full_mask.clone()
                    mask_all_latent[:, prompt_len:attn_len] = 0

                    for mname, m_use in [
                        ("ctrl_baseline_T", full_mask),
                        ("ctrl_kv_mask_tail_half", mask_tail_half),
                        ("ctrl_kv_mask_all_latent", mask_all_latent),
                    ]:
                        lc = copy.deepcopy(cache_T)
                        exp = finish_explicit_with_mask(engine, lc, m_use, prob["gold"], settings, greedy=True)
                        del lc
                        rec = {
                            "exp": "3C_correct_control",
                            "model": model_key,
                            "protocol": item["protocol"],
                            "problem_id": item["problem_id"],
                            "T": T,
                            "step0_correct": item["step0_correct"],
                            "method": mname,
                            "gold": prob["gold"],
                            **exp,
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        all_out.append(rec)
                    del cache_T
                fh.flush()
            finally:
                engine.close()
                torch.cuda.empty_cache()

    print("\n=== CLEAN PROTOCOL-EXACT 3B (FRTW DEGRADED RECOVERY) ===")
    by_mm = defaultdict(list)
    for r in all_out:
        if r["exp"] == "3B_degraded_frtw":
            by_mm[(r["model"], r["method"])].append(r)
    for (m, meth), grp in sorted(by_mm.items()):
        rec = sum(r["correct"] for r in grp)
        s0w = [r for r in grp if not r["step0_correct"]]
        print(f"  {m:11s} | {meth:22s} | RECOVERY={rec}/{len(grp)} ({100*rec/len(grp):5.1f}%) | step0_wrong={sum(r['correct'] for r in s0w)}/{len(s0w)}")

    print("\n--- Per-trace 3B Details ---")
    by_t = defaultdict(dict)
    for r in all_out:
        if r["exp"] == "3B_degraded_frtw":
            k = (r["model"], r["problem_id"], r["T"], r["t_star"], r["step0_correct"], r["gold"])
            by_t[k][r["method"]] = "OK" if r["correct"] else f"X({r['predicted_answer']})"
    for (m, pid, T, ts, s0, g), md in sorted(by_t.items()):
        print(f"  {m:11s} {pid:16s} T={T:2d} t*={ts:2d} s0={str(s0):5s} gold={g:>5s} | " + " | ".join(f"{k}:{v}" for k, v in md.items()))

    print("\n=== CLEAN PROTOCOL-EXACT 3C (CORRECT CONTROL PRESERVATION) ===")
    by_cm = defaultdict(list)
    for r in all_out:
        if r["exp"] == "3C_correct_control":
            by_cm[(r["model"], r["method"])].append(r)
    for (m, meth), grp in sorted(by_cm.items()):
        kept = sum(r["correct"] for r in grp)
        lc = [r for r in grp if not r["step0_correct"]]
        print(f"  {m:11s} | {meth:25s} | PRESERVED={kept}/{len(grp)} ({100*kept/len(grp):5.1f}%) | latent_computed={sum(r['correct'] for r in lc)}/{len(lc)}")


if __name__ == "__main__":
    main()
