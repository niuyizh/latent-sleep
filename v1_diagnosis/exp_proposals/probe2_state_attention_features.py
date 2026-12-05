#!/usr/bin/env python3
"""Probe 2: State Dynamics & Attention Feature Mining (V1 Diagnosis).

Compares internal trajectory features across Probe-1 behavioral classes:
  - final_correct (normal converging)
  - first_right_then_wrong (latent degradation: right at t>=1 then lost)
  - stalled_truncated (GRPO low-entropy collapse / truncation)
  - never_right (ordinary failure)

Extracts:
  A. Geometry & Second-Order Dynamics (hidden cosine, velocity norm, curvature 1-cos(v_t, v_{t-1}),
     relative acceleration ||v_t - v_{t-1}||/||v_{t-1}||, windowed SVD effective rank, drift from h_0)
  B. Attention Mechanics via eager attention (raw & normalized attention entropy by layer band,
     attention mass split into BOS / Problem Prompt / <think> / Prior Soft Tokens / Last-4 Soft Tokens)
  C. Aligned before-vs-after analysis around:
     - Peak correct step t* for First-Right-Then-Wrong trajectories
     - Stall trigger step for Stalled trajectories

Shared-GPU discipline:
- torch.cuda.set_per_process_memory_fraction(0.25, device=0)
- Computes attention scalars on the fly inside torch.inference_mode(); never stores full attention matrices.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)

REPO_ROOT = Path("/nfs-data2/niuyizhuo/latent-sleep-exploration")
sys.path.insert(0, str(REPO_ROOT))

from latent_sleep.engine import GenerationSettings
from latent_sleep.experiments import read_result_rows


def _entropy_from_logits(logits: torch.Tensor) -> float:
    lp = torch.log_softmax(logits.float(), dim=-1)
    p = lp.exp()
    return float((-(p * lp).sum(dim=-1)).item())


def _window_effective_rank(mat: torch.Tensor) -> float | None:
    """Spectral effective rank exp(H(s^2 / sum(s^2))) of mean-centered rows."""
    if mat.shape[0] < 3:
        return None
    centered = mat.float() - mat.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered)
    energy = s.pow(2)
    total = float(energy.sum().item())
    if total <= 1e-12:
        return 1.0
    p = (energy / total).clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def compute_trajectory_geometry(
    hiddens: list[torch.Tensor],
    embeddings: list[torch.Tensor],
    window: int = 6,
) -> list[dict[str, float | None]]:
    """Compute first-order, second-order (velocity/acceleration/curvature), drift, and local rank."""
    n = len(hiddens)
    rows: list[dict[str, float | None]] = []
    if n == 0:
        return rows
    h0 = hiddens[0].float()
    velocities: list[torch.Tensor | None] = [None] * n
    emb_velocities: list[torch.Tensor | None] = [None] * n

    for t in range(n):
        ht = hiddens[t].float()
        et = embeddings[t].float()
        h_cos = None
        h_vel_rel = None
        h_curv = None
        h_acc_rel = None
        e_curv = None
        e_vel_rel = None
        if t >= 1:
            hp = hiddens[t - 1].float()
            ep = embeddings[t - 1].float()
            h_cos = float(F.cosine_similarity(ht, hp, dim=0).item())
            vt = ht - hp
            et_v = et - ep
            velocities[t] = vt
            emb_velocities[t] = et_v
            h_vel_rel = float(vt.norm().item() / max(1e-8, hp.norm().item()))
            e_vel_rel = float(et_v.norm().item() / max(1e-8, ep.norm().item()))
            if t >= 2 and velocities[t - 1] is not None:
                vp = velocities[t - 1]
                ep_v = emb_velocities[t - 1]
                vn_t = float(vt.norm().item())
                vn_p = float(vp.norm().item())
                if vn_t > 1e-8 and vn_p > 1e-8:
                    h_curv = float(1.0 - F.cosine_similarity(vt, vp, dim=0).item())
                    h_acc_rel = float((vt - vp).norm().item() / vn_p)
                en_t = float(et_v.norm().item())
                en_p = float(ep_v.norm().item())
                if en_t > 1e-8 and en_p > 1e-8:
                    e_curv = float(1.0 - F.cosine_similarity(et_v, ep_v, dim=0).item())

        drift_cos_h0 = float(F.cosine_similarity(ht, h0, dim=0).item())
        local_rank = None
        if t + 1 >= 3:
            start = max(0, t + 1 - window)
            local_rank = _window_effective_rank(torch.stack(hiddens[start : t + 1]))

        rows.append(
            {
                "hidden_cosine": h_cos,
                "hidden_vel_rel": h_vel_rel,
                "hidden_curvature": h_curv,
                "hidden_accel_rel": h_acc_rel,
                "emb_vel_rel": e_vel_rel,
                "emb_curvature": e_curv,
                "cos_to_h0": drift_cos_h0,
                "local_eff_rank": local_rank,
            }
        )
    return rows


def extract_attention_scalars(
    attentions: tuple[torch.Tensor, ...],
    prompt_len: int,
    think_len: int,
    cur_seq_len: int,
) -> dict[str, float]:
    """Compute attention entropy and zone mass from the last query position across layers."""
    # Each layer tensor has shape (1, num_heads, q_len, kv_len); take last query token [-1]
    num_layers = len(attentions)
    # Bands: early [0..4], mid [5..10], late [11..15] for 16-layer LLaMA-3.2-1B
    bands = {
        "all": range(0, num_layers),
        "early": range(0, min(5, num_layers)),
        "mid": range(min(5, num_layers), min(11, num_layers)),
        "late": range(min(11, num_layers), num_layers),
    }
    think_start = max(1, prompt_len - think_len)
    latent_start = prompt_len
    recent_start = max(latent_start, cur_seq_len - 4)
    log_len = math.log(max(2, cur_seq_len))

    per_layer_ent: list[float] = []
    per_layer_bos: list[float] = []
    per_layer_prompt: list[float] = []
    per_layer_think: list[float] = []
    per_layer_latent: list[float] = []
    per_layer_recent_latent: list[float] = []

    for attn in attentions:
        # shape: (num_heads, kv_len)
        a = attn[0, :, -1, :].float().clamp_min(1e-12)
        ent = -(a * a.log()).sum(dim=-1).mean().item()
        per_layer_ent.append(float(ent))
        per_layer_bos.append(float(a[:, 0].mean().item()))
        per_layer_prompt.append(float(a[:, 1:think_start].sum(dim=-1).mean().item()))
        per_layer_think.append(float(a[:, think_start:latent_start].sum(dim=-1).mean().item()))
        if cur_seq_len > latent_start:
            per_layer_latent.append(float(a[:, latent_start:cur_seq_len].sum(dim=-1).mean().item()))
            per_layer_recent_latent.append(
                float(a[:, recent_start:cur_seq_len].sum(dim=-1).mean().item())
            )
        else:
            per_layer_latent.append(0.0)
            per_layer_recent_latent.append(0.0)

    out: dict[str, float] = {}
    for bname, idx_range in bands.items():
        idxs = list(idx_range)
        if not idxs:
            continue
        ent_mean = float(np.mean([per_layer_ent[i] for i in idxs]))
        out[f"attn_ent_{bname}"] = ent_mean
        out[f"attn_ent_norm_{bname}"] = ent_mean / log_len
        if bname in {"all", "mid", "late"}:
            out[f"attn_bos_{bname}"] = float(np.mean([per_layer_bos[i] for i in idxs]))
            out[f"attn_prompt_{bname}"] = float(np.mean([per_layer_prompt[i] for i in idxs]))
            out[f"attn_think_{bname}"] = float(np.mean([per_layer_think[i] for i in idxs]))
            out[f"attn_latent_{bname}"] = float(np.mean([per_layer_latent[i] for i in idxs]))
            out[f"attn_recent_latent_{bname}"] = float(
                np.mean([per_layer_recent_latent[i] for i in idxs])
            )
    return out


class EagerDiagnosticRunner:
    def __init__(self, model_path: Path, device: str = "cuda:0") -> None:
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=self.dtype,
            attn_implementation="eager",
            local_files_only=True,
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.embedding = self.model.get_input_embeddings()
        self.think_ids = [int(x) for x in self.tokenizer("<think>", add_special_tokens=False)["input_ids"]]
        self.end_think_ids = [int(x) for x in self.tokenizer("</think>", add_special_tokens=False)["input_ids"]]
        self.end_think_id = self.end_think_ids[0]

    def build_prompt(self, problem: str) -> torch.Tensor:
        messages = [
            {
                "role": "user",
                "content": "Please reason step by step, and put your final answer within \\boxed{}.\n"
                + problem,
            }
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids[-len(self.think_ids) :] != self.think_ids:
            ids.extend(self.think_ids)
        return torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)

    def _latent_embedding(self, logits: torch.Tensor, settings: GenerationSettings) -> torch.Tensor:
        top_logits, original_ids = torch.topk(logits, settings.top_k, dim=-1)
        original_weights = torch.softmax(top_logits, dim=-1)
        if not settings.add_gumbel_noise:
            chosen_ids, chosen_weights = original_ids, original_weights
        elif settings.noise_mode == "sft_topk":
            log_probs = torch.log_softmax(top_logits, dim=-1)
            gumbels = -torch.empty_like(log_probs).exponential_().log()
            scores = log_probs + settings.noise_scale * gumbels
            chosen_ids = original_ids
            chosen_weights = torch.softmax(scores / settings.gumbel_temperature, dim=-1)
        else:
            full_log_probs = torch.log_softmax(logits, dim=-1)
            full_probs = full_log_probs.exp()
            sorted_probs, sorted_ids = torch.sort(full_probs, descending=True, dim=-1)
            cumulative = sorted_probs.cumsum(dim=-1)
            valid_sorted = (cumulative - sorted_probs) < settings.top_p
            valid_sorted[:, : settings.top_k] = True
            valid = torch.zeros_like(valid_sorted).scatter(1, sorted_ids, valid_sorted)
            sampling_log_probs = full_log_probs.masked_fill(~valid, float("-inf"))
            gumbels = -torch.empty_like(sampling_log_probs).exponential_().log().clamp(-1.5, 3.0)
            if settings.use_one_sided_gumbel:
                gumbels = gumbels + 1.5
            scores = sampling_log_probs + settings.noise_scale * gumbels
            chosen_scores, chosen_ids = torch.topk(scores, settings.top_k, dim=-1)
            chosen_weights = torch.softmax(chosen_scores / settings.gumbel_temperature, dim=-1)
        tok_emb = F.embedding(chosen_ids, self.embedding.weight)
        return (tok_emb * chosen_weights.to(tok_emb.dtype).unsqueeze(-1)).sum(dim=1)

    def trace_features(
        self,
        problem: str,
        seed: int,
        settings: GenerationSettings,
        saved_embeddings: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        import random

        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        prompt_ids = self.build_prompt(problem)
        prompt_len = int(prompt_ids.shape[1])
        think_len = len(self.think_ids)
        hiddens_cpu: list[torch.Tensor] = []
        embs_cpu: list[torch.Tensor] = []
        step_records: list[dict[str, Any]] = []

        with torch.inference_mode():
            attn_mask = torch.ones((1, prompt_len), dtype=torch.long, device=self.device)
            outputs = self.model.model(
                input_ids=prompt_ids,
                attention_mask=attn_mask,
                use_cache=True,
                output_attentions=True,
                return_dict=True,
            )
            hidden = outputs.last_hidden_state[:, -1, :]
            logits = self.model.lm_head(hidden).float()
            cache = outputs.past_key_values
            attn_len = prompt_len
            attn_scalars = extract_attention_scalars(
                outputs.attentions, prompt_len, think_len, attn_len
            )
            del outputs

            max_steps = (
                int(saved_embeddings.shape[0])
                if saved_embeddings is not None
                else settings.max_latent_steps
            )
            for step in range(max_steps):
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                top1_id = int(logits.argmax(dim=-1).item())
                if saved_embeddings is None and top1_id == self.end_think_id:
                    break
                if saved_embeddings is not None:
                    emb = saved_embeddings[step].to(device=self.device, dtype=self.dtype).view(1, -1)
                else:
                    emb = self._latent_embedding(logits, settings)

                hiddens_cpu.append(hidden.squeeze(0).detach().float().cpu())
                embs_cpu.append(emb.squeeze(0).detach().float().cpu())

                rec: dict[str, Any] = {
                    "step": step,
                    "token_entropy": _entropy_from_logits(logits),
                    "top1_prob": float(probs[top1_id].item()),
                    "top1_id": top1_id,
                    "end_think_prob": float(probs[self.end_think_id].item()),
                    **attn_scalars,
                }
                step_records.append(rec)

                attn_len += 1
                attn_mask = torch.ones((1, attn_len), dtype=torch.long, device=self.device)
                outputs = self.model.model(
                    inputs_embeds=emb.unsqueeze(1),
                    attention_mask=attn_mask,
                    past_key_values=cache,
                    use_cache=True,
                    output_attentions=True,
                    return_dict=True,
                )
                hidden = outputs.last_hidden_state[:, -1, :]
                logits = self.model.lm_head(hidden).float()
                cache = outputs.past_key_values
                attn_scalars = extract_attention_scalars(
                    outputs.attentions, prompt_len, think_len, attn_len
                )
                del outputs

            del cache

        geom = compute_trajectory_geometry(hiddens_cpu, embs_cpu)
        for rec, g in zip(step_records, geom):
            rec.update(g)
        return step_records

    def close(self) -> None:
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def select_balanced_probe2_traces(probe1_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Select balanced representative traces per model across Probe-1 categories."""
    rows = read_result_rows(probe1_path)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    chosen: dict[str, list[dict[str, Any]]] = {}
    for model_key, mrows in by_model.items():
        # Deduplicate by (problem_id, seed)
        uniq: dict[tuple[str, int], dict[str, Any]] = {}
        for r in mrows:
            key = (r["problem_id"], int(r["seed"]))
            if key not in uniq:
                uniq[key] = r
        items = list(uniq.values())

        def pick(predicate, limit: int) -> list[dict[str, Any]]:
            cand = [x for x in items if predicate(x) and x["replayed_latent_steps"] >= 3]
            cand.sort(key=lambda x: (x["problem_id"], int(x["seed"])))
            return cand[:limit]

        # Take ALL first-right-then-wrong (latent), up to 20
        frtw = pick(
            lambda x: x["category"]
            in {"first_right_then_wrong_latent", "truncated_first_right_then_wrong"},
            20,
        )
        stalled = pick(
            lambda x: x["truncated_latent"]
            and x["category"] not in {"first_right_then_wrong_latent", "truncated_first_right_then_wrong"},
            12,
        )
        correct = pick(lambda x: x["category"] == "final_correct", 15)
        never = pick(lambda x: x["category"] == "never_right", 15)

        seen_keys: set[tuple[str, int]] = set()
        merged: list[dict[str, Any]] = []
        for group_name, grp in [
            ("first_right_then_wrong", frtw),
            ("stalled_truncated", stalled),
            ("normal_correct", correct),
            ("never_right", never),
        ]:
            for x in grp:
                k = (x["problem_id"], int(x["seed"]))
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                y = dict(x)
                y["_group"] = group_name
                merged.append(y)
        chosen[model_key] = merged
    return chosen


def summarize_probe2(out_path: Path) -> None:
    rows = read_result_rows(out_path)
    by_mg: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_mg[(r["model"], r["group"])].append(r)

    keys = [
        "token_entropy",
        "hidden_cosine",
        "hidden_curvature",
        "hidden_accel_rel",
        "local_eff_rank",
        "attn_ent_all",
        "attn_ent_norm_all",
        "attn_prompt_all",
        "attn_latent_all",
        "attn_recent_latent_all",
        "attn_bos_all",
        "attn_latent_late",
        "attn_prompt_late",
    ]
    print("\n" + "=" * 100)
    print("PROBE 2: STATE DYNAMICS & ATTENTION FEATURE COMPARISON")
    print("=" * 100)
    for (model, grp), grp_rows in sorted(by_mg.items()):
        print(f"\n[{model} | {grp}] n_traces={len(grp_rows)}, mean_T={np.mean([len(r['steps']) for r in grp_rows]):.1f}")
        # Compare trajectory mean AND last-quarter mean
        for seg_name, sl in [("FULL", lambda s: s), ("LAST_Q", lambda s: s[max(0, (3 * len(s)) // 4) :])]:
            vals = {}
            for k in keys:
                arr = [
                    float(st[k])
                    for r in grp_rows
                    for st in sl(r["steps"])
                    if st.get(k) is not None
                ]
                vals[k] = float(np.mean(arr)) if arr else float("nan")
            print(
                f"  {seg_name:6s} | tokH={vals['token_entropy']:.3f} cos={vals['hidden_cosine']:.4f} "
                f"curv={vals['hidden_curvature']:.3f} acc={vals['hidden_accel_rel']:.3f} rank={vals['local_eff_rank']:.2f} | "
                f"attnH={vals['attn_ent_all']:.3f}(n={vals['attn_ent_norm_all']:.3f}) "
                f"P={vals['attn_prompt_all']:.3f} L={vals['attn_latent_all']:.3f} "
                f"RecL={vals['attn_recent_latent_all']:.3f} BOS={vals['attn_bos_all']:.3f} "
                f"| Late(P={vals['attn_prompt_late']:.3f}, L={vals['attn_latent_late']:.3f})"
            )

        # For first_right_then_wrong, split strictly BEFORE vs AFTER last_correct_step!
        if grp == "first_right_then_wrong":
            pre_stats, post_stats = defaultdict(list), defaultdict(list)
            for r in grp_rows:
                t_star = r.get("last_correct_step")
                if t_star is None:
                    continue
                for st in r["steps"]:
                    bucket = pre_stats if st["step"] < t_star else post_stats
                    for k in keys:
                        if st.get(k) is not None:
                            bucket[k].append(float(st[k]))
            for label, b in [("PRE_t*", pre_stats), ("POST_t*", post_stats)]:
                if not b["token_entropy"]:
                    continue
                print(
                    f"  {label:6s} | tokH={np.mean(b['token_entropy']):.3f} cos={np.mean(b['hidden_cosine']):.4f} "
                    f"curv={np.mean(b['hidden_curvature']):.3f} acc={np.mean(b['hidden_accel_rel']):.3f} "
                    f"rank={np.mean(b['local_eff_rank']):.2f} | "
                    f"attnH={np.mean(b['attn_ent_all']):.3f}(n={np.mean(b['attn_ent_norm_all']):.3f}) "
                    f"P={np.mean(b['attn_prompt_all']):.3f} L={np.mean(b['attn_latent_all']):.3f} "
                    f"RecL={np.mean(b['attn_recent_latent_all']):.3f}"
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
        default=REPO_ROOT / "v1_diagnosis" / "exp_proposals" / "outputs" / "probe2_state_attention.jsonl",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Load problem text map + original source rows (for settings & tensor_path)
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

    chosen = select_balanced_probe2_traces(args.probe1)
    done: set[tuple[str, str, int]] = set()
    if args.out.exists():
        for r in read_result_rows(args.out):
            done.add((r["model"], r["problem_id"], int(r["seed"])))

    model_dirs = {
        "latent_grpo": REPO_ROOT / "models" / "latent-grpo-top10",
        "latent_sft": REPO_ROOT / "models" / "latent-sft-top10",
    }

    from latent_sleep.result_paths import resolve_result_path

    for model_key in ["latent_grpo", "latent_sft"]:
        items = [x for x in chosen.get(model_key, []) if (model_key, x["problem_id"], int(x["seed"])) not in done]
        print(f"=== Probe 2 Eager Attention: {model_key} ({len(items)} traces) ===", flush=True)
        if not items:
            continue
        runner = EagerDiagnosticRunner(model_dirs[model_key], device="cuda:0")
        try:
            for idx, item in enumerate(items, start=1):
                src = source_lookup[(model_key, item["problem_id"], int(item["seed"]))]
                prob = all_problems[item["problem_id"]]
                saved_emb = None
                if src.get("tensor_path"):
                    tp = resolve_result_path(src["tensor_path"], REPO_ROOT)
                    if tp.exists():
                        td = torch.load(tp, map_location="cpu", weights_only=False)
                        saved_emb = td["latent_embeddings"]
                        del td
                settings = GenerationSettings(**src["settings"])
                steps = runner.trace_features(prob["problem"], int(item["seed"]), settings, saved_emb)
                rec = {
                    "model": model_key,
                    "group": item["_group"],
                    "category": item["category"],
                    "problem_id": item["problem_id"],
                    "dataset": item["dataset"],
                    "seed": int(item["seed"]),
                    "latent_steps": len(steps),
                    "first_correct_step": item.get("first_correct_step"),
                    "last_correct_step": item.get("last_correct_step"),
                    "joint_stall_trigger": item.get("joint_stall_trigger"),
                    "steps": steps,
                }
                with args.out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done.add((model_key, item["problem_id"], int(item["seed"])))
                if idx % 10 == 0 or idx == len(items):
                    print(f"  [{model_key}] {idx}/{len(items)} ({item['_group']} T={len(steps)})", flush=True)
        finally:
            runner.close()

    summarize_probe2(args.out)


if __name__ == "__main__":
    main()
