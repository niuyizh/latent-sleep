# Project Progress (`latent-sleep`)

> Last updated: 2026-12-05 (Asia/Shanghai)  
> Historical V0–V1 baseline & E0–E4 migration logs: see [reports/exploratory_report.md](reports/exploratory_report.md) and [reports/v1_progress.md](reports/v1_progress.md).

## Current Phase: V2 — Minimal Pilot (`Micro-Wake`)

### Completed V1 Closure (Codex Frozen 300-Problem Audit: `v1_diagnosis/verified/`)
- Confirmed across 300 brand-new non-heldout questions ([RESULTS.md](v1_diagnosis/verified/RESULTS.md)):
  - GRPO `stall = 19/300`, `degradation = 12/300` (3 Type-1 + 9 Type-2); SFT `stall = 0/300`, `degradation = 22/300`.
  - GRPO `t=3` curvature (`0.806` ROC-AUC) & attention entropy (`0.798` ROC-AUC) reliably warn of stalls.
  - RoPE-controlled 3A audit confirmed KV-Cache masking drives stall escape (`+31.67 to +35.00 pp`, `p=0.016–0.062`), independent of RoPE reset.

### Completed Explorer Agent V2 Minimal Pilot (`v2_intervention/exp_proposals/`)
- [x] **Micro-Wake Pilot** ([pilot_micro_wake.py](v2_intervention/exp_proposals/pilot_micro_wake.py), [micro_wake_pilot.md](v2_intervention/exp_proposals/micro_wake_pilot.md)) on 61 Codex-frozen GRPO problems (**19 stall + 12 degradation + 30 fixed-seed controls**, 0 heldout overlap, 61/61 bitwise replay verified, contiguous RoPE asserted, 512-token cap, strict numerical `\boxed{...}` grading):
  - **Pre-pilot structural discovery**: Full-weight `Latent-GRPO` (and `Latent-SFT`) suffered **catastrophic forgetting of natural-language English CoT**; injecting English CoT cues triggers immediate `-` collapse, while free discrete mode emits compressed digit/symbol streams or collapses to `-`.
  - **Stall Group (`n=19`, 17/19 GSM8K-Hard)**: **0/19 (0.0%) Recovery across ALL 11 conditions** — including `t=0` Native LLaMA Chat CoT (`0/19`, 19/19 `-` collapse), `t=0` Discrete `<think>` CoT (`0/19`, 19/19 `-` collapse), `t=3` Micro-Wake (`0/19`), and `t_trigger` KV-clean Micro-Wake (`0/19`, even when `+cool3` broke collapse to EOS on 5/19). By contrast, `t=3 Forced-Exit` cuts compute **15.6×** (`176.0 → 11.3` tokens) with 0 accuracy loss.
  - **Degradation Group (`n=12`)**: Real Recovery observed — `C3a_native_chat` `4/12 (+4/-0)`, `C4b_t3_keep_latent_cot` **`3/12 (+3/-0)`** (strictly beating `C4a_clean_prompt_cot` `2/12`, halving `-` collapse `4/12 vs 9/12`, and uniquely solving Type-2 `gsm8k_hard:149` and `gsm8k_aug:316` via latent-to-discrete arithmetic handoff), and `C4c_t3_forced_exit` **`6/12 (50.0%, +6/-0)`** at only `9.0` total tokens (`0/12` collapse).
  - **Control Group (`n=30`, Baseline `17/30`)**: Ungated discrete Micro-Wake harms controls (`C4a_clean`: `-5/30`, `299.4` tokens; `C4b_keep`: `-3/30`, `216.0` tokens, `12/30` `-` collapse), whereas `C4c_t3_forced_exit` preserves `16/30 (-1/30)` at `9.1` tokens.

### Next Steps (V2 Decision Point)
1. **Decisive Capability Disentanglement**: Evaluate untuned base `LLaMA-3.2-1B-Instruct` (with intact English CoT) on these exact 31 failure problems (19 stall + 12 degradation) to separate *1B capability ceiling* from *Latent-GRPO English CoT amnesia*.
2. **Route V2 Architecture Accordingly**:
   - If base 1B English CoT solves a meaningful share of the 19 stalls → pursue **Adapter/LoRA-Toggle Micro-Wake** (restoring native CoT on wake without full-weight amnesia).
   - If base 1B English CoT also fails on the 19 GSM8K-Hard stalls → pivot V2 to **Compute-Optimal Early-Exit (`t=3` stall warning → `Forced-Exit`)** + **State-Gated Degradation Recovery** (or evaluate on a stronger/non-amnesic latent checkpoint).
3. Keep all 10 `heldout` GSM8K-Hard problems strictly locked.

---

## Historical Phase: V1 — Failure Mechanism Diagnosis

### Completed Prior Work (V0 & V1 E0–E4)
- **V0**: Baseline E0, trajectory E1 (800 traces), correct-path interpolation E2, naive recovery E3.
- **V1 E0–E4**: Exact stall replay (8/8), Cold Stop around stall trigger (0/40 recovery), expanded sampling E2 (3,328 traces across 52 problems × 16 paths × 4 groups), layerwise logit-lens E3 (Layer 8 entropy ~9.55 vs final ~0.12–0.16), non-LED escape E4 (0/650 recovery on stalled GRPO sources).

### Completed Explorer Agent V1 Diagnostic Probes (`v1_diagnosis/exp_proposals/`)
All probes strictly restricted to non-`heldout` data (V0 50-problem split + V1-E2 `development`/`control`) under shared-GPU discipline (`set_per_process_memory_fraction(0.25, device=0)`, no wall-clock latency reporting).

- [x] **Probe 1 — Forced-Exit Trajectory Audit** ([probe1_forced_exit.py](v1_diagnosis/exp_proposals/probe1_forced_exit.py), 186/186 exact length replay):
  - **Termination Failure (`truncated_already_correct`) = 0/31 (0%)** across all truncated GRPO & SFT trajectories.
  - **Latent Degradation (`First-Right-Then-Wrong`) = 7.4%–12.0% of wrong trajectories** across both GRPO and SFT (V0 & V1-Hard-Dev censuses).
  - **Structural Asymmetry Discovered**: In GRPO unbiased censuses (80 problems), **31/31 (100%)** final-correct solutions were already correct at `t=0` (zero soft tokens; `gained=0, lost=1`), while 4 wrong traces transiently found the right answer at `t=1..4` and overwrote it (+6.0–6.7 pp oracle headroom). In SFT V0-50, soft tokens genuinely drove accuracy from `36.0% → 54.0%` (`+11 gained / -2 lost`), while SFT Hard-Dev suffered net degradation (`16.7% → 10.0%`).
- [x] **Probe 2A & 2B — Full-Corpus Geometry & Eager Attention Mining** ([probe2a_offline_geometry.py](v1_diagnosis/exp_proposals/probe2a_offline_geometry.py), [probe2_state_attention_features.py](v1_diagnosis/exp_proposals/probe2_state_attention_features.py)):
  - **150/150 (100%)** non-heldout V1-E2 stalled GRPO traces collapse to the exact same token `-`, with divergence starting at **step 3–6** (long before `joint_stall_trigger` at median step 34–43).
  - **Opposite-Sign Curvature**: GRPO stall = low-rank straight-line collapse (`curv 1.34 → 0.51–0.81`, `last6_eff_rank 3.58 → 2.11`); SFT truncation = high-curvature back-and-forth oscillation (`curv 1.57–1.70`, `cosH0 = 0.005`).
  - **Attention Echo Chamber & Prompt Starvation**: During GRPO stall, token entropy collapses (`2.43 → 0.14`) while normalized attention entropy diffuses (`0.388 → 0.508`), Problem Prompt attention halves (`0.365 → 0.169`), and Latent KV attention jumps 5× (`0.076 → 0.395`). Fixed-`t` confound audit isolates a clean length-matched early warning at **GRPO step `t=3`** (`cos 0.792 vs 0.548`, `curv 1.17 vs 1.45`, `attnH_n 0.334 vs 0.395`).
- [x] **Probe 3A–3D — Lightweight Causal Interventions (KV-Mask & Orthogonal Projection)** ([probe3_causal_intervention.py](v1_diagnosis/exp_proposals/probe3_causal_intervention.py), [probe3bc_degraded_and_controls.py](v1_diagnosis/exp_proposals/probe3bc_degraded_and_controls.py), [probe3d_capability_controlled_recovery.py](v1_diagnosis/exp_proposals/probe3d_capability_controlled_recovery.py)):
  - **Stall Attractor Causality (3A, 546 rollouts & 3D, 210 rollouts)**: At `t_trigger`, pure embedding orthogonal projection without KV-masking fails (`0–2/39` natural end, `31–39/39` re-stall), whereas **Selective KV-Mask + Orth PC1 + 3-step `-` cooling** yields **24/39 (61.5%) natural end** and cuts re-stalling from **39/39 → 4/39 (10.3%)** (and `0/15` on `gsm8k_hard:915`), reducing continuation forward steps from `148.3 → 84.3`.
  - **Escape ≠ Recovery**: Late-stage (`t_trigger`) Recovery remains **0/234** (3A) and **0/90** (3D on capability-positive `gsm8k_hard:915`). Early-stage (`t_early=5`) orthogonal projection shows a preliminary `2/15` vs `1/15` recovery signal on `gsm8k_hard:915` (underpowered; premature `kv_mask+orth_pc1` backfires with `15/15` stall).
  - **Degraded FRTW Recovery & Safety Trade-off (3B & 3C)**: Protocol-exact in-place `kv_mask_tail_half` recovers **4/4 (100%)** degraded SFT traces and `gsm8k_hard:265` on GRPO, while `orth_drift_step` recovers GRPO `gsm8k_hard:954` and SFT `gsm8k_hard:1102`. On correct controls, `kv_mask_tail_half` preserves **10/10 (100%)** GRPO controls but destroys **6/10** latent-computed SFT controls, proving KV eviction must be **state-gated**.
- [x] **Diagnosis Report & Handoff**: Written concise [v1_diagnosis/exp_proposals/hypothesis_and_findings.md](v1_diagnosis/exp_proposals/hypothesis_and_findings.md) with explicit hypotheses, observations, and 6 Codex audit risk points.

### Next Steps (Handoff to Codex / V1 Closure)
1. Audit **RoPE position-offset confound** in in-place KV masking vs contiguous KV eviction (Risk #1).
2. Scale-verify **GRPO `t=0` shortcut bypass** under stochastic decoding across full V0+V1-E2 (Risk #2).
3. Mine `step0_wrong → latent_right → final_wrong` SFT degradation traces at scale & verify state-gated KV consolidation before any V2 Sleep design (Risk #3–#5).
4. Keep all 10 `heldout` GSM8K-Hard questions strictly locked until final V1/V2 validation.
