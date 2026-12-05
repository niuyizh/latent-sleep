# V2 Micro-Wake Pilot Report (`pilot_micro_wake.py`)

> **Agent**: Explorer Agent (`latent-sleep`, V2 Minimal Pilot)  
> **Date**: 2026-12-05 (Asia/Shanghai)  
> **Source Cohort**: Codex frozen 300-problem `Latent-GRPO` census ([RESULTS.md](../../v1_diagnosis/verified/RESULTS.md), `v1_diagnosis/verified/outputs/census-grpo-*.jsonl` + `questions.jsonl`), **0/10 heldout overlap verified**.  
> **Target Splits (61 unique problems)**:
> - **Stall Group (`n = 19`)**: all `stall_trigger is not None` problems (17 `gsm8k_hard`, 1 `gsm8k_aug`, 1 `svamp`).
> - **Degradation Group (`n = 12`)**: all `degradation != "none"` problems — 3 Type-1 (`multiarith:114, 262`, `svamp:466`) + 9 Type-2 (5 `gsm8k_aug`, 2 `gsm8k_hard`, 2 `multiarith`).
> - **Control Group (`n = 30`)**: fixed-seed (`20261205`) random sample from the remaining 269 normal problems.
>
> **Protocol**: Exact bitwise replay verified 61/61 against Codex's frozen `latent_steps`, `stall_trigger`, `latent_top1_ids`, `t0.strict_correct`, and `final.strict_correct`. All explicit/discrete rollouts use greedy decoding, `max_new_tokens = 512`, Codex's strict numerical single-`\boxed{...}` grader (`strict_correct`), and strictly contiguous RoPE (`cache_len_start == rope_start` asserted on every rollout). Shared-GPU cap `0.25`; wall-clock latency omitted.

---

## 1. Critical Pre-Pilot Discovery: Catastrophic Forgetting of Natural-Language CoT

Before running the 61-problem pilot, probing `models/latent-grpo-top10` (and `latent-sft-top10`) across 6 prompt variants revealed a structural constraint of the frozen checkpoint itself:
1. Its tokenizer `chat_template` appends `<think>` automatically (`...<|start_header_id|>assistant<|end_header_id|>\n\n<think>`).
2. Even when `<think>` is stripped to the **native LLaMA-3.2-1B-Instruct chat template**, or given an explicit English CoT system prompt / `"Step 1: "` / `"Let's solve this step by step.\n"`, **`Latent-GRPO` cannot generate natural-language English CoT**. Injecting English CoT cues causes immediate collapse to `--------...` even on trivial arithmetic (`15 - 6 + 12`), while free discrete generation emits compressed symbol/digit streams ending in `</think>\boxed{...}` (e.g., `'9</-9</think>\boxed{21}'`).
3. Therefore, to avoid prompt confounds while honoring the native LLaMA-3.2 template requirement, Condition 3 and Condition 4a report **both**:
   - `native_chat_cot` (`C3a` / `C4a_native`): native LLaMA-3.2-1B-Instruct chat template **without `<think>`** (`rope_start = p_native`).
   - `think_discrete_cot` (`C3b` / `C4a_think`): checkpoint prompt **with `<think>`** switched to discrete 1-hot token decoding (`rope_start = p`).

---

## 2. Core Comparison Table (All 61 Problems, Strict Numerical `\boxed{...}`)

### A. GRPO Stall Group (`n = 19`, `reached_t3 = 19/19`)

| Condition | Strict Acc (Recovery) | Gain / Loss vs Base | Mean Latent Steps | Mean Explicit Tokens | Mean Total Tokens | Discrete `-` Collapse |
|---|---:|---:|---:|---:|---:|---:|
| **C1. Baseline (Native Latent-GRPO)** | 0/19 (0.0%) | +0 / -0 | 128.0 | 48.0 | 176.0 | 0/19 *(latent stalled)* |
| **C2. `t=0` Forced-Exit (`</think>`)** | 0/19 (0.0%) | +0 / -0 | 0.0 | 7.1 | **7.1** | 0/19 |
| **C3a. `t=0` Native LLaMA Chat CoT (no `<think>`)** | **0/19 (0.0%)** | +0 / -0 | 0.0 | 512.0 | 512.0 | **19/19** |
| **C3b. `t=0` Discrete `<think>` CoT** | **0/19 (0.0%)** | +0 / -0 | 0.0 | 512.0 | 512.0 | **19/19** |
| **C4a. Micro-Wake @ `t=3` (`clean_prompt_cot`, `<think>`)** | 0/19 (0.0%) | +0 / -0 | 3.0 | 512.0 | 515.0 | 19/19 |
| **C4a'. Micro-Wake @ `t=3` (`clean_native_cot`, no `<think>`)** | 0/19 (0.0%) | +0 / -0 | 3.0 | 512.0 | 515.0 | 19/19 |
| **C4b. Micro-Wake @ `t=3` (`keep_latent_cot`, RoPE=`p+3`)** | 0/19 (0.0%) | +0 / -0 | 3.0 | 512.0 | 515.0 | 19/19 |
| *C4c. Ref: `t=3` Forced-Exit (`</think>`, 0 CoT)* | 0/19 (0.0%) | +0 / -0 | 3.0 | 8.3 | **11.3** | 0/19 |
| **C5a. Micro-Wake @ `t_trigger` (KV-clean, contiguous RoPE)** | 0/19 (0.0%) | +0 / -0 | 54.9 | 512.0 | 566.9 | 19/19 |
| **C5b. Micro-Wake @ `t_trigger` (KV-clean + 3-step `-` cool)** | 0/19 (0.0%) | +0 / -0 | 54.9 | 390.6 | 445.5 | 14/19 *(5/19 EOS)* |
| **C5c. Micro-Wake @ `t_trigger` (Full latent reset, RoPE=`p`)** | 0/19 (0.0%) | +0 / -0 | 54.9 | 512.0 | 566.9 | 19/19 |

### B. GRPO Degradation Group (`n = 12`: 3 Type-1 + 9 Type-2; `reached_t3 = 11/12`)

| Condition | Strict Acc (Recovery) | Gain / Loss vs Base | Mean Latent Steps | Mean Explicit Tokens | Mean Total Tokens | Discrete `-` Collapse |
|---|---:|---:|---:|---:|---:|---:|
| **C1. Baseline (Native Latent-GRPO)** | 0/12 (0.0%) | +0 / -0 | 5.1 | 6.1 | 11.2 | 0/12 |
| **C2. `t=0` Forced-Exit (`</think>`)** | 3/12 (25.0%) | **+3 / -0** | 0.0 | 6.1 | **6.1** | 0/12 |
| **C3a. `t=0` Native LLaMA Chat CoT (no `<think>`)** | **4/12 (33.3%)** | **+4 / -0** | 0.0 | 305.2 | 305.2 | 7/12 |
| **C3b. `t=0` Discrete `<think>` CoT** | 2/12 (16.7%) | +2 / -0 | 0.0 | 388.6 | 388.6 | 9/12 |
| **C4a. Micro-Wake @ `t=3` (`clean_prompt_cot`, `<think>`)** | 2/12 (16.7%) | +2 / -0 | 2.9 | 387.9 | 390.8 | 9/12 |
| **C4a'. Micro-Wake @ `t=3` (`clean_native_cot`, no `<think>`)** | 4/12 (33.3%) | +4 / -0 | 2.9 | 304.8 | 307.8 | 7/12 |
| **C4b. Micro-Wake @ `t=3` (`keep_latent_cot`, RoPE=`p+3`)** | **3/12 (25.0%)** | **+3 / -0** | 2.9 | 181.8 | 184.7 | **4/12** |
| *C4c. Ref: `t=3` Forced-Exit (`</think>`, 0 CoT)* | **6/12 (50.0%)** | **+6 / -0** | 2.9 | 6.1 | **9.0** | **0/12** |

### C. Normal Control Group (`n = 30`, `reached_t3 = 27/30`; false-trigger stress test)

| Condition | Strict Acc | Gain / Loss vs Base | Mean Latent Steps | Mean Explicit Tokens | Mean Total Tokens | Discrete `-` Collapse |
|---|---:|---:|---:|---:|---:|---:|
| **C1. Baseline (Native Latent-GRPO)** | 17/30 (56.7%) | +0 / -0 | 5.3 | 6.2 | 11.6 | 0/30 |
| **C2. `t=0` Forced-Exit (`</think>`)** | 16/30 (53.3%) | +0 / -1 | 0.0 | 6.2 | **6.2** | 0/30 |
| **C3a. `t=0` Native LLaMA Chat CoT (no `<think>`)** | 13/30 (43.3%) | +0 / -4 | 0.0 | 280.3 | 280.3 | 16/30 |
| **C3b. `t=0` Discrete `<think>` CoT** | 12/30 (40.0%) | +0 / -5 | 0.0 | 297.2 | 297.2 | 17/30 |
| **C4a. Micro-Wake @ `t=3` (`clean_prompt_cot`, `<think>`)** | 12/30 (40.0%) | +0 / -5 | 2.9 | 296.5 | 299.4 | 17/30 |
| **C4a'. Micro-Wake @ `t=3` (`clean_native_cot`, no `<think>`)** | 13/30 (43.3%) | +0 / -4 | 2.9 | 279.8 | 282.7 | 16/30 |
| **C4b. Micro-Wake @ `t=3` (`keep_latent_cot`, RoPE=`p+3`)** | 14/30 (46.7%) | +0 / -3 | 2.9 | 213.1 | 216.0 | 12/30 |
| *C4c. Ref: `t=3` Forced-Exit (`</think>`, 0 CoT)* | **16/30 (53.3%)** | **+0 / -1** | 2.9 | 6.2 | **9.1** | **0/30** |

*(Note: Loose accuracy equaled Strict accuracy in every single cell of all three tables.)*

---

## 3. Key Verdict & Mechanistic Analysis

### Key Verdict on Condition 3 (Capability Ceiling vs Reasoning-Space Trap)
- **On the 19 Stall problems, Condition 3 (`t=0` Explicit CoT upper bound) scores `0/19 (0.0%)` in BOTH native chat (`C3a`) and `<think>` discrete (`C3b`) modes**, with **19/19 collapsing into `-` for 512 tokens**. Even when `C5b` (`KV-clean + 3-step '-' cool`) successfully escapes discrete collapse on 5/19 problems and emits valid `\boxed{...}` guesses (`gsm8k_hard:1081`, `160`, `522`, `gsm8k_aug:119`, `svamp:482`), all 5 answers miss multi-digit/large-number gold targets (e.g., `24000000` vs `75455064000.0`; `11760` vs `109044.0`).
- **Honest conclusion**: On the 19 GRPO stall problems (17/19 GSM8K-Hard), **switching out of latent space inside the same `Latent-GRPO` weights CANNOT convert Escape into Recovery**. The failure is a **compound bottleneck**: (1) **1B capability ceiling** on hard multi-digit arithmetic, compounded by (2) **catastrophic forgetting of natural-language CoT** in the full-weight fine-tuned `Latent-GRPO` checkpoint (so discrete mode falls into the *same* `-` sink as soft tokens!).

### Genuine Positive Signal on the 12 Degradation Problems (`keep_latent_cot` vs `clean_prompt_cot`)
- On the 12 degradation problems, **Micro-Wake DOES recover real Type-2 answers**, and **`keep_latent_cot` (`C4b`) strictly dominates `clean_prompt_cot` (`C4a_think`)**:
  - **Higher recovery**: `3/12` vs `2/12`, with **half the discrete `-` collapse rate** (`4/12` vs `9/12` on degradation; `12/30` vs `17/30` on controls) and **53% lower total token cost** (`184.7` vs `390.8`).
  - **Unique latent-to-discrete handoff**: On **`gsm8k_hard:149`** (`gold=860`) and **`gsm8k_aug:316`** (`gold=156`), *every* `t=0` method (`C2`, `C3a`, `C3b`) and `t=3` forced-exit (`C4c`) failed — **ONLY `C4b_t3_keep_latent_cot` solved them**, visibly completing partial arithmetic carried by `t=1..3` soft tokens (`'140.</-500...360360860-860</think>\boxed{860}'` and `'/*100</-70 e78-782156-156</think>\boxed{156}'`).
- **Surprise MVP — `C4c_t3_forced_exit`**: Simply forcing `</think>` at `t=3` (0 CoT tokens) recovers **6/12 (50.0%)** of the degradation group (`multiarith:114, 262, 357`, `gsm8k_aug:801, 982`, `gsm8k_hard:1086`), cuts stall compute by **15.6×** (`176.0 → 11.3`), suffers **0% `-` collapse**, and loses only **1/30** on controls (`gsm8k_aug:268`, the single control requiring latent steps 4..6).

### False-Trigger Cost Warning on Controls (`n = 30`)
- Running discrete CoT (`C4a` / `C4b`) on a false-triggered normal problem is **severely harmful** inside `Latent-GRPO`: it loses **3–5/30** already-correct problems (`-10.0 to -16.7 pp`), induces discrete `-` collapse on **12–17/30** problems, and inflates compute **18.6×–25.8×** (`11.6 → 216–299` tokens).

---

## 4. Risks & Recommendations for Codex / V2 Next Step

1. **Do NOT build a same-weight "Micro-Wake to English CoT" architecture on `Latent-GRPO-Top10`**: The checkpoint has lost natural-language CoT; discrete waking inherits the `-` attractor and harms controls when false-triggered.
2. **Audit Base `Llama-3.2-1B-Instruct` Upper Bound (Missing Locally)**: Because base `Llama-3.2-1B-Instruct` is not cached on disk, we have not yet separated *"1B model cannot solve these 19 GSM8K-Hard problems even with intact English CoT"* from *"Latent-GRPO forgot English CoT"*. Checking base `Llama-3.2-1B-Instruct` on these exact 31 problems is a 1-minute decisive test:
   - If base `Llama-3.2-1B-Instruct` ALSO scores ~0/19 on the stall group → stall problems are fundamentally capability-bound; V2 should pivot to **Compute-Optimal Early-Exit (`t=3` stall warning → `Forced-Exit`, 15.6× savings)** + **Degradation Recovery** (or move to a stronger / non-amnesic latent model).
   - If base `Llama-3.2-1B-Instruct` CAN solve a large share of the 19 stall problems via English CoT → **Adapter/LoRA-Toggle Micro-Wake** (disabling the latent adapter during Wake to restore native English CoT) becomes a crisp, high-impact ICML V2 mechanism!
3. **Check `t=3` Forced-Exit vs Latent-SFT**: Since `C4c_t3_forced_exit` achieved `6/12` recovery on GRPO degradation with only `-1/30` control loss (while `t=3` features in Codex's audit only predict `stall` at ~0.80 AUC, not `degradation`), any V2 degradation trigger must be decoupled from the `t=3` stall detector.
4. **Raw Outputs**: Full 61-problem JSONL records with explicit `cache_len_start`, `rope_start`, `t_clean`, and `text_preview` saved in `v2_intervention/exp_proposals/outputs/micro_wake_shard{0,1}.jsonl`.
