#!/usr/bin/env python3
"""Probe 3D: Capability-Controlled Recovery Test on Mixed Stall/Correct Problem (gsm8k_hard:915).

Tests 15 paired seeds per method at both t_early (step 5) and t_trigger (step 36) on the
single V1-E2 dev problem where Pass@16 > 0 AND stalling occurs, directly separating
"attractor trap" from "1B capability ceiling".
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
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
    continue_with_mask,
    find_early_onset,
    orthogonal_project,
    recent_pc1,
    replay_prefix_with_info,
)


def main() -> None:
    out_path = REPO_ROOT / "v1_diagnosis" / "exp_proposals" / "outputs" / "probe3d_capability_controlled_915.jsonl"
    if out_path.exists():
        out_path.unlink()

    v1_problems = {
        r["problem_id"]: r
        for r in read_result_rows(REPO_ROOT / "results" / "v1" / "expanded" / "split.jsonl")
        if r.get("split_role") == "development"
    }
    uni_rows = read_result_rows(
        REPO_ROOT / "results" / "v1" / "expanded" / "latent_grpo__unified_topk.jsonl"
    )
    row = next(
        r
        for r in uni_rows
        if r["problem_id"] == "gsm8k_hard:915" and r.get("joint_stall_trigger") is not None
    )
    prob = v1_problems["gsm8k_hard:915"]
    td = torch.load(resolve_result_path(row["tensor_path"], REPO_ROOT), map_location="cpu", weights_only=False)
    embs = td["latent_embeddings"]
    del td
    settings = GenerationSettings(**row["settings"])

    engine = LatentEngine(REPO_ROOT / "models" / "latent-grpo-top10", device="cuda:0", dtype="bfloat16")
    trials = 15
    base_seed = 95_000_000
    all_rows = []
    try:
        minus_id = int(engine.tokenizer("-", add_special_tokens=False)["input_ids"][0])
        minus_emb = engine.embedding.weight[minus_id].detach().float().cpu()
        t_trig = int(row["joint_stall_trigger"])
        t_early = find_early_onset(row, minus_id)
        t_clean = max(1, min(t_early, t_trig - 1))
        gumbel_settings = replace(settings, add_gumbel_noise=True, noise_mode="sft_topk")

        with out_path.open("a", encoding="utf-8") as fh:
            for timing_name, t_int in [("t_early", t_early), ("t_trigger", t_trig)]:
                cache, prompt_len, attn_len, _ = replay_prefix_with_info(
                    engine, prob["problem"], embs, t_int
                )
                full_mask = torch.ones((1, attn_len), dtype=torch.long, device=engine.device)
                mask_contam = full_mask.clone()
                m_start = t_clean if timing_name == "t_trigger" else max(1, t_int - 2)
                if prompt_len + m_start < attn_len:
                    mask_contam[:, prompt_len + m_start : attn_len] = 0
                mask_all_latent = full_mask.clone()
                mask_all_latent[:, prompt_len:attn_len] = 0

                cur_emb = embs[t_int].float()
                pc1_dir = recent_pc1(embs, t_int + 1, window=min(6, t_int + 1))
                emb_orth_pc1 = orthogonal_project(cur_emb, pc1_dir, lam=1.0)
                emb_orth_minus = orthogonal_project(cur_emb, minus_emb, lam=1.0)
                src_top1 = int(row["latent_top1_ids"][t_int])
                rem_steps = max(8, settings.max_latent_steps - t_int)

                methods = [
                    ("baseline_continue", full_mask, cur_emb, settings, 0, None),
                    ("kv_mask_contaminated", mask_contam, cur_emb, gumbel_settings, 0, None),
                    ("kv_mask_all_latent", mask_all_latent, cur_emb, gumbel_settings, 0, None),
                    ("orth_pc1_pure", full_mask, emb_orth_pc1, gumbel_settings, 0, None),
                    ("orth_top1_pure", full_mask, emb_orth_minus, gumbel_settings, 0, None),
                    ("kv_mask_plus_orth_pc1", mask_contam, emb_orth_pc1, gumbel_settings, 0, None),
                    ("kv_mask_plus_orth_cool3", mask_contam, emb_orth_pc1, gumbel_settings, 3, minus_id),
                ]
                for mname, mask_use, emb_use, ms, cool_s, sup_id in methods:
                    for tr in range(trials):
                        seed = base_seed + tr
                        res = continue_with_mask(
                            engine,
                            cache,
                            mask_use,
                            emb_use,
                            None,
                            seed,
                            ms,
                            prob["gold"],
                            rem_steps,
                            source_top1=src_top1,
                            suppress_token_steps=cool_s,
                            suppress_token_id=sup_id,
                        )
                        rec = {
                            "problem_id": "gsm8k_hard:915",
                            "timing": timing_name,
                            "t_int": t_int,
                            "method": mname,
                            "trial": tr,
                            "seed": seed,
                            "gold": prob["gold"],
                            **res,
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        all_rows.append(rec)
                del cache
                fh.flush()
    finally:
        engine.close()
        torch.cuda.empty_cache()

    print("\n=== PROBE 3D: CAPABILITY-CONTROLLED RECOVERY ON gsm8k_hard:915 (n=15 trials/cell) ===")
    by_tm = defaultdict(list)
    for r in all_rows:
        by_tm[(r["timing"], r["method"])].append(r)
    for (t, m), grp in sorted(by_tm.items()):
        n = len(grp)
        rec = sum(r["correct"] for r in grp)
        nat = sum(r["escape_sustained_natural_end"] for r in grp)
        rest = sum(r["reentered_stall"] for r in grp)
        fwd = np.mean([r["total_cont_forward_steps"] for r in grp])
        preds = [r["predicted_answer"] for r in grp if r["predicted_answer"]]
        print(
            f"  {t:9s} | {m:25s} | REC={rec:2d}/{n} ({100*rec/n:4.1f}%) | "
            f"nat_end={nat:2d}/{n} | re_stall={rest:2d}/{n} | cont_fwd={fwd:5.1f}"
        )


if __name__ == "__main__":
    main()
