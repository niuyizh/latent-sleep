# V1 Failure-Mechanism Diagnosis: Hypotheses, Findings, and Codex Audit Risks

> **Agent**: Explorer Agent (`latent-sleep`, V1 Diagnosis)  
> **Date**: 2026-12-05 (Asia/Shanghai)  
> **Scope & Data Hygiene**: Strictly non-`heldout` splits only — V0 50-problem balanced benchmark (`results/split.jsonl` + `results/trajectories/`) and V1-E2 GSM8K-Hard `development` + `control` splits (`results/v1/expanded/`). Zero heldout problems touched. All GPU runs capped via `torch.cuda.set_per_process_memory_fraction(0.25, device=0)`. Wall-clock latency omitted by shared-GPU protocol.

---

## Executive Summary (3 Core Mechanistic Takeaways)

1. **GRPO Stall/Truncation is 0% "Termination Failure" and 100% Early Monomodal Attractor Collapse (`-`)**: Across **31/31** truncated traces (V0 GRPO 8, V1-E2 unique dev stalled GRPO 16, V1 Hard Dev official 5, V0 SFT 2), forced-exit accuracy is **0/31 at every step $t \in [0, 128]$**. Across **150/150 (100%)** non-heldout V1-E2 stalled GRPO traces, the tail collapses to the exact same token `-`, with onset beginning at **step 3–6** (long before `joint_stall_trigger` at median step 34–43).
2. **"First-Right-Then-Wrong" (Latent Degradation) is Real (~7.4%–12.0% of Failures) & Reveals a Sharp GRPO vs SFT Asymmetry**:
   - **Latent-GRPO** exhibits **Zero-Step Bypass + Transient-Answer Fragility**: across 80 unbiased census problems (V0-50 + V1-Hard-Dev-30), **31/31 (100%)** of GRPO's final-correct answers were already correct at `t = 0` (before any soft token, direct `\boxed{...}<|eot_id|>`), giving `gained = 0 / 80, lost = 1 / 80`. Yet on **4/49 wrong traces**, soft tokens *did* transiently compute the exact right answer (`t = 1..4`, lifting oracle best-step accuracy by +6.0 to +6.7 pp) before subsequent soft tokens overwrote it.
   - **Latent-SFT** genuinely computes in latent space on mixed benchmarks (V0-50: `t=0` 36.0% → final 54.0%, **+11 gained / -2 lost**), but suffers sustained overthinking degradation on hard problems (V1-Hard-Dev-30: `t=0` 16.7% → final 10.0%, **0 gained / 2 lost**, e.g. `gsm8k_hard:1116` correct across steps `0..4` then destroyed over steps `6..19`).
3. **Causal Separation of Escape vs Recovery (KV-Cache Pollution is Causally Necessary for Stall Persistence, Not Sufficient for Late Recovery)**:
   - At `t_trigger` (deep stall), **pure embedding orthogonal projection without KV masking completely fails to escape** (`0/39`–`2/39` natural end, `31–39/39` re-stall), whereas **Selective KV-Cache Masking + Orthogonal PC1 Projection + 3-step `-` cooling** achieves **24/39 (61.5%) natural termination** and drops re-stalling from **39/39 (100%) → 4/39 (10.3%)** (and **0/15** on `gsm8k_hard:915`), cutting continuation forward steps from `148.3 → 84.3`.
   - **Crucially, Escape ≠ Recovery**: late-stage intervention at `t_trigger` yields **0/234 Recovery** across Probe 3A and **0/90 Recovery** even on the capability-positive mixed problem `gsm8k_hard:915`. True **Recovery** occurred only (a) on **degraded First-Right-Then-Wrong traces** via in-place `kv_mask_tail_half` (**4/4 = 100%** SFT, **1/5** GRPO `gsm8k_hard:265`) and `orth_drift_step` (GRPO `gsm8k_hard:954`, SFT `gsm8k_hard:1102`), and (b) preliminarily at **`t_early = 5`** on `gsm8k_hard:915` (`2/15 = 13.3%` vs `1/15 = 6.7%` baseline). However, unselective tail-half KV masking destroys **6/10** latent-computed SFT correct controls, proving any Sleep-like KV reorganization must be **state-gated**.

---

## Experiment 1 — Forced-Exit Trajectory Audit (`probe1_forced_exit.py`)

- **Script**: `v1_diagnosis/exp_proposals/probe1_forced_exit.py`
- **Output**: `v1_diagnosis/exp_proposals/outputs/probe1_forced_exit.jsonl` (186 traces, 186/186 `length_exact`)
- **Protocol**: Single-pass replay cloning KV-cache at grid `t ∈ {0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128} ∪ {T}`, appending `</think>` + deterministic greedy decoding (`T=0`) to read out current latent belief without decoding-sampling noise.

### Hypotheses
- **H1a (Termination Failure)**: A non-trivial share of truncated (`T=128`) GRPO trajectories already hold the right answer and fail only to emit `</think>`.
- **H1b (Latent Degradation / First-Right-Then-Wrong)**: A measurable share of wrong trajectories reach the correct answer at some intermediate step `t < T` and subsequently degrade.

### Observed Phenomena

| Model | Cohort | $n$ | `t=0` Acc | Final Greedy Acc | Net Latent (`+gain / -loss`) | Wrong ($n_w$) | FRTW (any $t \ge 0$) | FRTW ($t \ge 1$) | Strict Computed ($t \ge 1, t_0$ wrong) → Lost | Truncated (`ok@128 / any_ok`) | Oracle Best-Step Acc |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|
| `latent_grpo` | `v0_census_50` | 50 | 26/50 (52.0%) | 25/50 (50.0%) | `+0 / -1` | 25 | 3/25 (12.0%) | 2/25 (8.0%) | 2/25 (8.0%) | `0` | 28/50 (56.0%) |
| `latent_grpo` | `v1_hard_dev_census_30` | 30 | 6/30 (20.0%) | 6/30 (20.0%) | `+0 / -0` | 24 | 2/24 (8.3%) | 2/24 (8.3%) | 2/24 (8.3%) | `5 (0 / 0)` | 8/30 (26.7%) |
| `latent_grpo` | `v0_truncated` | 8 | 0/8 | 0/8 | `0 / 0` | 8 | 0/8 | 0/8 | 0/8 | `8 (0 / 0)` | 0/8 (0.0%) |
| `latent_grpo` | `v1_grpo_stalled_dev_unique` | 16 | 0/16 | 0/16 | `0 / 0` | 16 | 0/16 | 0/16 | 0/16 | `16 (0 / 0)` | 0/16 (0.0%) |
| `latent_sft` | `v0_census_50` | 50 | 18/50 (36.0%) | 27/50 (54.0%) | **`+11 / -2`** | 23 | 2/23 (8.7%) | 2/23 (8.7%) | 0/23 | `0` | 29/50 (58.0%) |
| `latent_sft` | `v1_hard_dev_census_30` | 30 | 5/30 (16.7%) | 3/30 (10.0%) | `+0 / -2` | 27 | 2/27 (7.4%) | 2/27 (7.4%) | 0/27 | `0` | 5/30 (16.7%) |
| `latent_sft` | `v0_truncated` | 2 | 0/2 | 0/2 | `0 / 0` | 2 | 0/2 | 0/2 | 0/2 | `2 (0 / 0)` | 0/2 (0.0%) |

**Verdict on H1a / H1b**:
- **H1a FALSIFIED (`0/31`)**: Zero truncated trajectories ever produced the correct answer at any checkpoint $t \in [0, 128]$.
- **H1b CONFIRMED (~7.4%–12.0% of wrong traces)**, with qualitatively distinct trajectories across models:
  - **GRPO transient-peak loss**: `gsm8k_hard:265` (`t=0..2: 50/48/50 → t=3,4: 20 [OK] → t=5: 18 [X]`), `gsm8k_aug:417` (`1040 → t=1: 3140 [OK] → 1040`), `gsm8k_hard:954` (`350 → t=1: 250 [OK] → 350`), `gsm8k_hard:915` (`15 → t=1: 16 [OK] → 15`), `svamp:174` (`t=0: 5 [OK] → t=1..5: 2`).
  - **SFT sustained-overthinking degradation**: `gsm8k_hard:1116` (`t=0..4: 4 [OK ×5] → t=6..19: 6/15/10`), `gsm8k_aug:16` (`t=0..4: 230 [OK ×5] → t=6,7: 310`), `gsm8k_hard:730` (`t=0,3,4,6,8: 8 [OK] → t=10..15: 9`), `gsm8k_hard:1102` (`t=0..2: 10 [OK] → t=3..7: 20`).
- **Unexpected Discovery (Zero-Step Bypass in GRPO)**: On 100% (31/31) of solved census problems, GRPO already outputs the exact boxed answer (`\boxed{...}<|eot_id|>`, 6 tokens, no explicit CoT) at `t=0`. RL reward optimization appears to have compressed solvable problems into the prompt representation while leaving latent continuation vulnerable to either overwriting transient discoveries or collapsing into `-`.

---

## Experiment 2 — State Geometry & Eager Attention Feature Mining (`probe2a_offline_geometry.py`, `probe2_state_attention_features.py`)

- **Scripts**: `probe2a_offline_geometry.py` (CPU full-corpus: 800 V0 tensors + 2,688 V1-E2 non-heldout traces) & `probe2_state_attention_features.py` (GPU eager-attention: 46 GRPO + 36 SFT traces across Probe-1 categories).
- **Outputs**: `outputs/probe2a_offline_geometry.json`, `outputs/probe2_state_attention.jsonl`.

### Hypotheses
- **H2a (Early Geometric Collapse)**: Stalled trajectories lose trajectory curvature and local effective rank well before `joint_stall_trigger` (median step 34–43).
- **H2b (Latent Self-Attention Echo Chamber)**: During stalling/degradation, attention shifts away from the Problem Prompt onto accumulated prior soft tokens, changing attention entropy distinctly from token entropy.

### Observed Phenomena
1. **100% Monomodal Attractor**: In V1-E2 non-heldout GRPO, **80/80 (`official`)** and **70/70 (`unified_topk`)** — **150/150 (100%)** — stalled traces have `-` as their tail-32 mode token.
2. **Stalling Starts at Step 3–6, Not Step 34–43** (V1-E2 `latent_grpo | official`):
   - At `t = 4`: `topk_effective_support` already drops from `9.0` (correct) to `5.4` (stalled).
   - At `t = 6`: stalled traces drop to `H = 1.55, cos = 0.879, k = 3.1` vs correct `H = 2.70, cos = 0.804, k = 9.1`.
   - By `t = 8`, **0% of correct GRPO traces** remain active (`alive = 0%`); by `t = 12`, **0% of non-stalled wrong traces** remain active.
3. **Opposite Second-Order Curvature for GRPO Stall vs SFT Truncation**:
   - Normal GRPO (`T=4.6`): high-curvature active exploration (`curv = 1.337`, `vel_rel = 0.863`, `last6_eff_rank = 3.58`).
   - Stalled GRPO (`T=128`): straight-line low-rank collapse (`curv = 0.509–0.809`, `vel_rel = 0.148`, `last6_eff_rank = 2.11–2.63`).
   - Truncated SFT (`T=128`, `n=2`): **opposite regime** — violent high-curvature back-and-forth oscillation (`curv = 1.565`, last quarter `1.695`, `cosH0 = 0.005`, `top1_repeat = 0.016`).
4. **Opposite-Sign Entropy Decoupling & Prompt Attention Starvation (Probe 2B)**:
   - Normal GRPO (`mean_T = 5.1`): `tokH = 2.432`, `attnH_norm = 0.388`, `Prompt P = 0.365`, `Latent L = 0.076` (`Late: P = 0.183, L = 0.072`).
   - Stalled GRPO (`LAST_Q`): Token entropy collapses (`2.432 → 0.137`) while **normalized Attention entropy diffuses upward** (`0.388 → 0.508`, raw `1.681 → 2.715`), **Prompt mass halves (`0.365 → 0.169`)**, and **Latent KV mass jumps 5× (`0.076 → 0.395`, Late `0.376`)** — mostly spread across old `-` tokens (`Recent-4 = 0.089`).
   - Truncated SFT (`LAST_Q`): Same Prompt Starvation (`Late P: 0.215 → 0.076`, `Late L: 0.123 → 0.511`).
5. **Length-Matched Confound Audit (Identical Step `t = 1..6`)**:
   - Much of the raw `P / L` shift is sequence-length dilution (`L` naturally grows with `t`), **NOT** a step-1 anomaly.
   - **Signals surviving strict fixed-`t` matching**:
     - **GRPO at `t = 3`**: stalled trajectories already exhibit sharply higher `cos` (`0.792` vs `0.548` normal), lower curvature (`1.17` vs `1.45`), and *sharper* normalized attention entropy (`0.334` vs `0.395`) — before later diffusing into the KV echo chamber.
     - **SFT at `t = 4..6`**: normal correct traces drop token entropy sharply at `t=4` (`1.48` vs `1.95` FRTW vs `2.25` never-right) and make a large semantic jump at `t=6` (`cos = 0.483` vs `0.622` FRTW vs `0.669` never-right).

---

## Experiment 3 — Lightweight Causal Interventions: Escape vs True Recovery (`probe3_*.py`)

- **Scripts & Outputs**:
  - `probe3_causal_intervention.py` → `outputs/probe3_causal_intervention.jsonl` (Exp 3A: 13 stalled GRPO dev traces [10 `unified_topk` + 3 `official`] × 2 timings × 7 methods × 3 trials = **546 rollouts**).
  - `probe3bc_degraded_and_controls.py` → `outputs/probe3bc_degraded_controls.jsonl` (Protocol-exact Exp 3B on all 9 FRTW degraded traces with in-place KV-mask vs RoPE-slice ablation + Exp 3C on 20 correct controls).
  - `probe3d_capability_controlled_recovery.py` → `outputs/probe3d_capability_controlled_915.jsonl` (Exp 3D: 15 paired trials/cell on capability-positive mixed problem `gsm8k_hard:915` = **210 rollouts**).

### Hypotheses
- **H3a (KV Attractor Causality)**: Masking contaminated soft-token KVs breaks the `-` attractor where pure single-step embedding projection fails.
- **H3b (Capability vs Trap Dissociation)**: On a mixed-capability problem (`gsm8k_hard:915`, Pass@16 > 0) or First-Right-Then-Wrong degraded traces, KV-masking / orthogonal denoising can produce true **Recovery**, not just **Escape**.

### Observed Phenomena

#### 3A. Stalled GRPO Dev Trajectories (`n = 39` rollouts/cell = 13 traces × 3 trials)

| Timing | Method | True Recovery | Natural End (`</think>`) | Re-entered Stall | Format Error | Mean Cont. Forward Steps |
|---|---|---:|---:|---:|---:|---:|
| `t_trigger` | `baseline_continue` | 0/39 (0.0%) | 0/39 (0.0%) | 39/39 (100.0%) | 39/39 | 148.3 |
| `t_trigger` | `orth_top1_pure` (no KV mask) | 0/39 (0.0%) | 0/39 (0.0%) | 39/39 (100.0%) | 39/39 | 148.3 |
| `t_trigger` | `orth_pc1_pure` (no KV mask) | 0/39 (0.0%) | 2/39 (5.1%) | 31/39 (79.5%) | 39/39 | 145.7 |
| `t_trigger` | `kv_mask_all_latent` | 0/39 (0.0%) | 11/39 (28.2%) | 28/39 (71.8%) | 20/39 | 105.6 |
| `t_trigger` | `kv_mask_contaminated` | 0/39 (0.0%) | 12/39 (30.8%) | 26/39 (66.7%) | 20/39 | 101.3 |
| `t_trigger` | `kv_mask_plus_orth_pc1` | 0/39 (0.0%) | 13/39 (33.3%) | 9/39 (23.1%) | 27/39 | 112.1 |
| `t_trigger` | **`kv_mask_plus_orth_cool3`** | **0/39 (0.0%)** | **24/39 (61.5%)** | **4/39 (10.3%)** | 23/39 | **84.3** |
| `t_early` | `baseline_continue` | 0/39 (0.0%) | 20/39 (51.3%) | 19/39 (48.7%) | 20/39 | 99.3 |
| `t_early` | `kv_mask_all_latent` | 0/39 (0.0%) | **26/39 (66.7%)** | **12/39 (30.8%)** | **12/39** | **70.7** |
| `t_early` | `kv_mask_contaminated` | **1/39 (2.6%)** | 23/39 (59.0%) | 16/39 (41.0%) | 16/39 | 87.2 |
| `t_early` | `kv_mask_plus_orth_pc1` | 0/39 (0.0%) | 8/39 (20.5%) | 21/39 (53.8%) | 35/39 | 159.5 |

#### 3D. Capability-Controlled Recovery on `gsm8k_hard:915` (`n = 15` paired seeds/cell; E2 base rate 1/16 = 6.25%)
- **At `t_trigger = 36`**: `kv_mask_contaminated` reaches **11/15 (73.3%) natural end** (vs `0/15` baseline, forward steps `157.0 → 51.6`), and `kv_mask_plus_orth_cool3/pc1` achieve **0/15 re-stall** (vs `15/15` baseline and `13–15/15` for pure orthogonal projection). **Yet Recovery at `t_trigger = 36` is `0/90` (0.0%) across all 6 interventions.**
- **At `t_early = 5`**: `orth_top1_pure`, `orth_pc1_pure`, and `kv_mask_plus_orth_cool3` reach **2/15 (13.3%) Recovery** vs `1/15 (6.7%)` baseline (not yet statistically significant at `n=15`). Crucially, premature `kv_mask_plus_orth_pc1` at `t_early = 5` backfires catastrophically (**`0/15` natural end, `15/15` re-stall**), showing a strong timing × intervention interaction.

#### 3B & 3C. Protocol-Exact FRTW Un-Corruption & Correct-Control Preservation (`probe3bc_degraded_controls.jsonl`)
- **Degraded SFT (`n = 4`, all `baseline_T = 0/4`)**: Unsupervised `kv_mask_tail_half` recovers **4/4 (100%)** (`gsm8k_aug:16`, `gsm8k_hard:1102`, `gsm8k_hard:1116`, `gsm8k_hard:730`), outperforming RoPE-reset slicing `slice_tail_half_rope` (**2/4 = 50%**); `orth_drift_step` recovers **1/4** (`gsm8k_hard:1102`).
- **Degraded GRPO (`n = 5`, all `baseline_T = 0/5`, 4 with `step0=False`)**: `kv_mask_tail_half` recovers `gsm8k_hard:265` (**1/5**; `kv_mask_post_peak` and `kv_mask_all_latent` recover **2/5**), while `orth_drift_step` independently recovers `gsm8k_hard:954` (**1/5**, where every KV mask failed!).
- **Correct Controls (`n = 10` per model)**:
  - **GRPO**: `ctrl_kv_mask_tail_half` preserves **10/10 (100%)** (`ctrl_kv_mask_all_latent` 9/10).
  - **SFT** (all 10 are latent-computed `step0=False` controls!): `ctrl_kv_mask_tail_half` preserves only **4/10 (40%)** (**6/10 destroyed!**), proving unselective KV pruning harms active latent computation.

---

## Critical Risk Points for Codex Verification (Must Audit Before V2!)

1. **RoPE Position-Offset Confound in In-Place KV Masking (HIGH PRIORITY)**:
   - On `latent_grpo gsm8k_hard:265` (`s0=False`, `slice_step0_rope = X(50)`), `kv_mask_all_latent` (masking all latent KVs via `attention_mask=0` while leaving `</think>` at RoPE position `P + T`) recovered `OK (20)`, whereas `slice_step0_rope` did not. Similarly on SFT `gsm8k_hard:1102` and `1116`, `kv_mask_tail_half` succeeded where `slice_tail_half_rope` failed.
   - **Codex test needed**: Explicitly compare (a) in-place `attention_mask=0` (shifted RoPE), (b) KV eviction with contiguous RoPE re-indexing, and (c) dummy-token RoPE padding, to verify how much of the readout change is true KV interference removal vs RoPE position shift!
2. **GRPO `t=0` Shortcut Bypass — Scale & Stochastic Decoding Check (HIGH PRIORITY)**:
   - Probe 1 used greedy decoding (`T=0`) on 80 unbiased problems and found `31/31` solved GRPO problems already correct at `t=0`.
   - **Codex test needed**: Verify across the full V0 + V1-E2 corpus (and with official stochastic explicit decoding `T=0.6, top_p=0.95`, plus multi-seed bootstrap) whether Latent-GRPO's latent steps yield **any** positive net accuracy gain over `t=0` direct exit, or whether RL truly collapsed solvable problems into zero-step shortcuts while only hard problems require genuine latent computation.
3. **SFT FRTW Sample Composition (`step0=True` Confound)**:
   - All 4 SFT FRTW cases found in the 80-problem census had `step0_correct = True` (so `slice_step0_rope` also got 4/4).
   - **Codex test needed**: Scan all 400 V0 SFT trajectories + 640 V1-E2 SFT dev trajectories to collect true `step0_wrong → t_mid_right → final_wrong` SFT degradation cases and test whether `kv_mask_tail_half` recovers *latent-computed* degraded SFT trajectories without relying on the `t=0` prior.
4. **Statistical Power on `t_early` Recovery & Generalization to Multi-Problem Mixed Set**:
   - The `t_early` lift on `gsm8k_hard:915` (`1/15 → 2/15`) is underpowered (`p > 0.5`).
   - **Codex test needed**: Identify additional mixed-capability stalled problems (e.g., from GSM8K-Aug or medium-difficulty splits where 1B Pass@16 is 10%–50%, avoiding GSM8K-Hard's 0%-capability floor) before concluding whether early KV/orthogonal reorganization improves Pass@1 on solvable problems.
5. **Eager vs SDPA Bitwise Parity & Length-Normalized Attention Baseline**:
   - Probe 2B used `attn_implementation="eager"` for attention extraction; verify `t=3` early-warning AUC across all 672 non-heldout V1-E2 traces using ROC-AUC / PR-AUC with question-level bootstrap before adopting any trigger threshold for V2.
6. **Held-out Integrity**:
   - All 10 `heldout` GSM8K-Hard problems in `results/v1/expanded/split.jsonl` remain 100% untouched by Explorer probes and reserved exclusively for Codex final validation.
