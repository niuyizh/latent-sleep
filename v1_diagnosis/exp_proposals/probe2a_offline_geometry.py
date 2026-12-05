#!/usr/bin/env python3
"""Probe 2A: Offline Full-Corpus Geometric & Second-Order Dynamics Audit (CPU-only).

Analyzes:
1. V0 E1 saved tensors (400 GRPO + 400 SFT traces, 50 problems):
   - Hidden velocity, second-order curvature 1 - cos(v_t, v_{t-1}), relative acceleration,
     local SVD effective rank (w=5), drift cos(h_T, h_0), top1 repeat rate.
   - Strict WITHIN-PROBLEM matched comparisons on mixed-outcome problems!
2. V1-E2 non-heldout corpus (2,688 traces across 4 groups):
   - Stall token taxonomy across all 150 dev stalled traces.
   - Early-warning separability (steps 0..10) between eventually-stalled vs normal-correct
     vs non-stalled-wrong GRPO trajectories!
   - Pre-stall vs at-stall vs post-stall trajectory geometry on saved E2 tensors.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/nfs-data2/niuyizhuo/latent-sleep-exploration")
sys.path.insert(0, str(REPO_ROOT))

from latent_sleep.experiments import read_result_rows
from latent_sleep.result_paths import resolve_result_path


def effective_rank(mat: torch.Tensor) -> float | None:
    if mat.shape[0] < 3:
        return None
    c = mat.float() - mat.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(c)
    e = s.pow(2)
    tot = float(e.sum().item())
    if tot <= 1e-12:
        return 1.0
    p = (e / tot).clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def tensor_geometry_summary(hidden: torch.Tensor, emb: torch.Tensor) -> dict[str, float | None]:
    """Compute trajectory-level geometric metrics from (T, D) hidden & embedding tensors."""
    T = int(hidden.shape[0])
    h = hidden.float()
    e = emb.float()
    out: dict[str, float | None] = {
        "T": float(T),
        "cos_mean": None,
        "vel_rel_mean": None,
        "curv_mean": None,
        "curv_lastq": None,
        "accel_rel_mean": None,
        "emb_curv_mean": None,
        "drift_cos_h0_end": None,
        "eff_rank_full": None,
        "eff_rank_last6": None,
    }
    if T >= 2:
        cos = F.cosine_similarity(h[1:], h[:-1], dim=-1)
        v = h[1:] - h[:-1]
        v_rel = v.norm(dim=-1) / h[:-1].norm(dim=-1).clamp_min(1e-8)
        out["cos_mean"] = float(cos.mean().item())
        out["vel_rel_mean"] = float(v_rel.mean().item())
        out["drift_cos_h0_end"] = float(F.cosine_similarity(h[-1], h[0], dim=0).item())
    if T >= 3:
        v = h[1:] - h[:-1]
        ev = e[1:] - e[:-1]
        vn0 = v[:-1].norm(dim=-1)
        vn1 = v[1:].norm(dim=-1)
        valid = (vn0 > 1e-8) & (vn1 > 1e-8)
        if valid.any():
            curv = 1.0 - F.cosine_similarity(v[1:][valid], v[:-1][valid], dim=-1)
            acc = (v[1:][valid] - v[:-1][valid]).norm(dim=-1) / vn0[valid]
            out["curv_mean"] = float(curv.mean().item())
            lq = max(1, len(curv) // 4)
            out["curv_lastq"] = float(curv[-lq:].mean().item())
            out["accel_rel_mean"] = float(acc.mean().item())
        en0 = ev[:-1].norm(dim=-1)
        en1 = ev[1:].norm(dim=-1)
        evalid = (en0 > 1e-8) & (en1 > 1e-8)
        if evalid.any():
            ecurv = 1.0 - F.cosine_similarity(ev[1:][evalid], ev[:-1][evalid], dim=-1)
            out["emb_curv_mean"] = float(ecurv.mean().item())
        out["eff_rank_full"] = effective_rank(h)
        out["eff_rank_last6"] = effective_rank(h[-min(6, T) :])
    return out


def analyze_v0_tensors() -> dict[str, Any]:
    print("=" * 95)
    print("PART 1: V0 E1 FULL-TENSOR GEOMETRY (400 GRPO + 400 SFT) & WITHIN-PROBLEM MATCHED AUDIT")
    print("=" * 95)
    summary: dict[str, Any] = {}
    for model_key in ["latent_grpo", "latent_sft"]:
        rows = read_result_rows(REPO_ROOT / "results" / "trajectories" / f"{model_key}.jsonl")
        enriched = []
        for r in rows:
            tp = resolve_result_path(r["tensor_path"], REPO_ROOT)
            td = torch.load(tp, map_location="cpu", weights_only=False)
            g = tensor_geometry_summary(td["hidden_last"], td["latent_embeddings"])
            ids = r["latent_top1_ids"]
            rep_rate = (
                sum(ids[i] == ids[i - 1] for i in range(1, len(ids))) / max(1, len(ids) - 1)
                if len(ids) >= 2
                else 0.0
            )
            g["top1_repeat_rate"] = rep_rate
            g["entropy_mean"] = float(np.mean(r["entropy"])) if r["entropy"] else None
            g["entropy_min"] = float(np.min(r["entropy"])) if r["entropy"] else None
            g["correct"] = bool(r["correct"])
            g["truncated"] = bool(r["truncated_latent"])
            g["problem_id"] = r["problem_id"]
            enriched.append(g)

        # Group averages: correct vs non-trunc wrong vs truncated
        groups = {
            "correct": [x for x in enriched if x["correct"]],
            "wrong_nontrunc": [x for x in enriched if not x["correct"] and not x["truncated"]],
            "truncated": [x for x in enriched if x["truncated"]],
        }
        print(f"\n[{model_key}] Global breakdown:")
        model_stats: dict[str, Any] = {"global": {}, "within_problem_mixed": {}}
        metrics = [
            "T",
            "entropy_mean",
            "cos_mean",
            "vel_rel_mean",
            "curv_mean",
            "curv_lastq",
            "accel_rel_mean",
            "emb_curv_mean",
            "drift_cos_h0_end",
            "eff_rank_full",
            "eff_rank_last6",
            "top1_repeat_rate",
        ]
        for gname, gitems in groups.items():
            if not gitems:
                continue
            vals = {
                m: float(np.mean([x[m] for x in gitems if x[m] is not None]))
                if any(x[m] is not None for x in gitems)
                else float("nan")
                for m in metrics
            }
            model_stats["global"][gname] = {"n": len(gitems), **vals}
            print(
                f"  {gname:15s} (n={len(gitems):3d}) | T={vals['T']:5.1f} H={vals['entropy_mean']:.3f} "
                f"cos={vals['cos_mean']:.4f} vel={vals['vel_rel_mean']:.3f} "
                f"curv={vals['curv_mean']:.3f}(lq={vals['curv_lastq']:.3f}) acc={vals['accel_rel_mean']:.3f} "
                f"eCurv={vals['emb_curv_mean']:.3f} cosH0={vals['drift_cos_h0_end']:.3f} "
                f"rank={vals['eff_rank_full']:.2f}(l6={vals['eff_rank_last6']:.2f}) rep={vals['top1_repeat_rate']:.3f}"
            )

        # Strict within-problem paired diff (wrong - correct) on mixed problems
        by_p = defaultdict(list)
        for x in enriched:
            by_p[x["problem_id"]].append(x)
        diffs: dict[str, list[float]] = defaultdict(list)
        mixed_pids = []
        for pid, items in sorted(by_p.items()):
            cs = [x for x in items if x["correct"]]
            ws = [x for x in items if not x["correct"]]
            if not cs or not ws:
                continue
            mixed_pids.append(pid)
            for m in metrics:
                cvals = [x[m] for x in cs if x[m] is not None]
                wvals = [x[m] for x in ws if x[m] is not None]
                if cvals and wvals:
                    diffs[m].append(float(np.mean(wvals) - np.mean(cvals)))
        print(f"  Within-problem paired diff (wrong - correct) across {len(mixed_pids)} mixed problems:")
        wp_out = {}
        for m in metrics:
            if diffs[m]:
                arr = np.asarray(diffs[m])
                pos = int((arr > 0).sum())
                wp_out[m] = {"mean_diff": float(arr.mean()), "pos_frac": f"{pos}/{len(arr)}"}
        print(
            "   ",
            " | ".join(
                f"{m}:{wp_out[m]['mean_diff']:+.3f}({wp_out[m]['pos_frac']})"
                for m in ["T", "entropy_mean", "cos_mean", "curv_mean", "eff_rank_last6", "drift_cos_h0_end", "top1_repeat_rate"]
                if m in wp_out
            ),
        )
        model_stats["within_problem_mixed"] = {"n_problems": len(mixed_pids), "diffs": wp_out}
        summary[model_key] = model_stats
    return summary


def analyze_v1_e2_stalls() -> dict[str, Any]:
    print("\n" + "=" * 95)
    print("PART 2: V1-E2 NON-HELDOUT STALL TAXONOMY & EARLY-WARNING SEPARABILITY (STEPS 0..15)")
    print("=" * 95)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(REPO_ROOT / "models" / "latent-grpo-top10"), local_files_only=True)
    out: dict[str, Any] = {}

    for proto in ["official", "unified_topk"]:
        rows = [
            r
            for r in read_result_rows(REPO_ROOT / "results" / "v1" / "expanded" / f"latent_grpo__{proto}.jsonl")
            if r.get("split_role") != "heldout"
        ]
        stalled = [r for r in rows if r.get("joint_stall_trigger") is not None]
        correct = [r for r in rows if r.get("correct")]
        wrong_ns = [r for r in rows if (not r.get("correct")) and r.get("joint_stall_trigger") is None]

        # Dominant last-32 top1 tokens in stalled traces
        last32_toks = Counter()
        per_trace_mode = Counter()
        for r in stalled:
            tail = r["latent_top1_ids"][-32:]
            for tid in tail:
                last32_toks[tid] += 1
            mode_id = Counter(tail).most_common(1)[0][0]
            per_trace_mode[mode_id] += 1

        print(f"\n[latent_grpo | {proto}] stalled={len(stalled)}, correct={len(correct)}, wrong_nonstall={len(wrong_ns)}")
        print(
            "  Dominant tail-32 mode token per stalled trace:",
            [(tok.decode([tid]), cnt) for tid, cnt in per_trace_mode.most_common(10)],
        )

        # Early step-by-step trajectory comparison at steps t = 1..15
        print("  Early step comparison (mean entropy | mean hidden_cos | mean topk_eff_support | pct still alive):")
        step_table = {}
        for t in [1, 2, 4, 6, 8, 10, 12, 16]:
            parts = []
            row_t = {}
            for name, grp in [("CORR", correct), ("WR_NS", wrong_ns), ("STALL", stalled)]:
                alive = [r for r in grp if len(r["entropy"]) > t]
                pct = 100.0 * len(alive) / max(1, len(grp))
                if alive:
                    h = float(np.mean([r["entropy"][t] for r in alive]))
                    c = float(np.mean([r["hidden_cosine"][t] for r in alive if r["hidden_cosine"][t] is not None]))
                    s = float(np.mean([r["topk_effective_support"][t] for r in alive]))
                    parts.append(f"{name}:H={h:.2f},c={c:.3f},k={s:.1f}({pct:4.0f}%)")
                    row_t[name] = {"alive_pct": pct, "entropy": h, "cos": c, "eff_k": s}
                else:
                    parts.append(f"{name}:alive=0%")
            print(f"    t={t:2d} | " + " | ".join(parts))
            step_table[t] = row_t

        # Analyze saved stalled tensors: pre-trigger vs post-trigger curvature & rank!
        pre_curvs, post_curvs, pre_ranks, post_ranks = [], [], [], []
        for r in stalled:
            if not r.get("tensor_path"):
                continue
            tp = resolve_result_path(r["tensor_path"], REPO_ROOT)
            if not tp.exists():
                continue
            td = torch.load(tp, map_location="cpu", weights_only=False)
            h = td["hidden_last"].float()
            trig = int(r["joint_stall_trigger"])
            if trig >= 6:
                g_pre = tensor_geometry_summary(h[:trig], td["latent_embeddings"][:trig])
                if g_pre["curv_mean"] is not None:
                    pre_curvs.append(g_pre["curv_mean"])
                if g_pre["eff_rank_last6"] is not None:
                    pre_ranks.append(g_pre["eff_rank_last6"])
            if h.shape[0] - trig >= 8:
                g_post = tensor_geometry_summary(h[trig:], td["latent_embeddings"][trig:])
                if g_post["curv_mean"] is not None:
                    post_curvs.append(g_post["curv_mean"])
                if g_post["eff_rank_last6"] is not None:
                    post_ranks.append(g_post["eff_rank_last6"])
        print(
            f"  Stalled tensors pre-vs-post trigger: "
            f"curv {np.mean(pre_curvs):.3f} -> {np.mean(post_curvs):.3f} | "
            f"last6_eff_rank {np.mean(pre_ranks):.2f} -> {np.mean(post_ranks):.2f}"
        )

        out[proto] = {
            "n_stalled": len(stalled),
            "tail_mode_tokens": {tok.decode([tid]): cnt for tid, cnt in per_trace_mode.most_common(10)},
            "step_table": step_table,
            "pre_vs_post": {
                "pre_curv": float(np.mean(pre_curvs)),
                "post_curv": float(np.mean(post_curvs)),
                "pre_rank6": float(np.mean(pre_ranks)),
                "post_rank6": float(np.mean(post_ranks)),
            },
        }
    return out


def main() -> None:
    v0 = analyze_v0_tensors()
    v1 = analyze_v1_e2_stalls()
    out_path = REPO_ROOT / "v1_diagnosis" / "exp_proposals" / "outputs" / "probe2a_offline_geometry.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"v0": v0, "v1_e2": v1}, indent=2, ensure_ascii=False))
    print(f"\nSaved offline geometry summary to {out_path}")


if __name__ == "__main__":
    main()
