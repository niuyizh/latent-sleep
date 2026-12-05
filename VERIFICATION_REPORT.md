# V1 独立复核报告

2026-12-05，ICML 审稿视角的项目内复核。范围为 [Explorer 诊断报告](v1_diagnosis/exp_proposals/hypothesis_and_findings.md) 和 [PROGRESS](PROGRESS.md) 中指定的三项。使用原 checkpoint、BF16、Transformers 4.51.1 与 SDPA。GPU 进程启动时分别设置 `set_per_process_memory_fraction(0.25)`。V1 的 10 道留出题未参与推理、评分或选参。

## 1. RoPE 位置混淆 [FAIL]

**SFT 的 4/4 原始结果得到复现。将其归因于与 RoPE 无关的 KV 去污染，未通过对照。** 在相同 RoPE 坐标下，屏蔽尾部 KV 让 4 条错误轨迹都变为正确。在相同可见 KV 下，将后续 RoPE 坐标改为连续编号，又让其中 2 条变回错误。

[原脚本](v1_diagnosis/exp_proposals/probe3bc_degraded_and_controls.py#L119) 从同一个 latent 前缀构造原地 mask 和半长回滚。固定版本的 Llama 前向默认从缓存长度创建 `cache_position`，并将其作为 `position_ids`。因此原地 mask 不改变新 token 的 RoPE 坐标，回滚同时缩短 cache 和改变后续坐标。复核将物理 `cache_position` 与 RoPE `position_ids` 分别传入，每个已裁剪 cache 的保留 K/V 均与从头重放到同一位置的 K/V 逐值相等。下表中 `P` 为 prompt 长度，`T` 为原 latent 长度，`k = T // 2`。

| 条件 | marker 前物理 cache | 可见前缀 | marker 起始 RoPE | SFT 退化源 | SFT 正确控制 |
|---|---:|---:|---:|---:|---:|
| 原始完整 KV | P+T | P+T | P+T | 0/4 | 10/10 |
| 原地 mask | P+T | P+k | P+T | 4/4 | 4/10 |
| 物理裁剪并保留 RoPE | P+k | P+k | P+T | 4/4 | 4/10 |
| 物理裁剪并连续编号 | P+k | P+k | P+k | 2/4 | 4/10 |
| 用不可见 dummy token 重建尾部 | P+T | P+k | P+T | 4/4 | 4/10 |

| SFT 题目 | Gold | T → k | 完整 KV | 原地 mask / 裁剪保坐标 / dummy | 裁剪连续编号 | t=0 |
|---|---:|---:|---:|---:|---:|---:|
| `gsm8k_aug:16` | 230 | 7 → 3 | 310 | 230 | 230 | 230 |
| `gsm8k_hard:1102` | 10 | 7 → 3 | 20 | 10 | 20 | 10 |
| `gsm8k_hard:1116` | 4 | 19 → 9 | 10 | 4 | 15 | 4 |
| `gsm8k_hard:730` | 8 | 15 → 7 | 9 | 8 | 8 | 8 |

原地 mask 的 14 个 SFT 回答与 Explorer 文本一致。保坐标物理裁剪和 dummy 对照也与 mask 的 14 个显式 token 串完全一致。裁剪可改变部分 BF16 logits，marker 后首步分布的最大总变差为 `1.98e-9`。逐值一致适用于保留 K/V 和显式 token 串。四个退化样本在 `t=0` 均已正确，无法用来估计对 latent 阶段首次获得的正确答案的恢复率。正确控制的 6/10 破坏在两种裁剪坐标下均复现，且发生在同一批题上。

GRPO 的 `gsm8k_hard:265` 是额外的同题交叉验证。Gold 为 20，完整 KV 答 18。保留前两个 latent 或剔除全部 latent 时，原地 mask、裁剪保坐标和 dummy 都答 20，连续编号均答 50。**剔除全部 latent 后，两种物理裁剪均只看到同一份 prompt KV，只改 RoPE 就能令 50 与 20 互换。** 这表明该例可以由位置条件化的 prompt 读出产生正确答案，实际可见 latent KV 为零。

审稿建议保留已复现的“固定原 RoPE 坐标时，屏蔽尾部 KV 改变了读出”。原结果不足以支持“4/4 来自可移植的 KV 去污染”或“污染 KV 是停滞持续的因果必要条件”。后者还需要针对 3A 的自然终止与再停滞终点复做坐标控制。逐题数据见 [SFT](v1_diagnosis/audit/outputs/rope__latent_sft__0.jsonl) 和 [GRPO](v1_diagnosis/audit/outputs/rope__latent_grpo__0.jsonl)。

## 2. GRPO 的 t=0 贪心读出 [PASS]

**未发现模板或评分造成贪心假阳性。31/31 的分母是贪心最终答对的题。** 在原 80 道题上，`t=0` 总准确率为 32/80，最终状态为 31/80，两者重叠 31 道。随机解码下出现了配对反例，因而 31/31 的结论应限定于原贪心协议。

- [模板](latent_sleep/engine.py#L189) 只输入指令和题目，末尾为完整 `<think>`。在 [Forced-Exit](v1_diagnosis/exp_proposals/probe1_forced_exit.py#L46) 中，从 prompt cache 的副本追加完整 `</think>`，以其最后一个 token 的 logits 开始贪心解码，只对新生成的显式文本评分。原数据、split 与 Probe 的题目和 gold 对齐检查为 80/80。独立复跑先生成 token，再对输出做唯一数值 boxed 匹配和精确数值比较。仓库评分与严格评分标签一致。
- 55 道用保存的 BF16 embedding，25 道以原 seed 重新生成，校验原答案文本、latent 步数和各步 Top-1。独立前向在 `t=0` 和 `t=T` 都 80/80 复现 Explorer 保存的文本。另将相同 prompt 和结束 marker 的 token IDs 一次 prefill，正确性 80/80 一致，显式 token 串 77/80 一致。剩余 3 道两种 prefill 都答错，说明 BF16 prefill 的执行方式会改变个别解码序列。两种 prefill 得到的 32 个正确零步答案均生成了 EOS。
- 80 道题中，`t=0` 的原始 Top-1 在 0 道满足引擎的自然终止条件。该比较测的是强制追加结束 marker 后的可读出答案。它衡量经过 prompt prefill 后还有多少题能从 latent 步骤受益。模型训练是否促成该现象需要另行对照。

| 固定 path-0 样本 | 独立题 | 贪心 t=0 | 贪心 t=T | 最终答对且 t=0 已正确 |
|---|---:|---:|---:|---:|
| V0 固定样本 | 50 | 26/50 | 25/50 | 25/25 |
| V1 Hard-Dev | 30 | 6/30 | 6/30 | 6/6 |
| 合计 | 80 | 32/80 | 31/80 | 31/31 |

固定同一条 latent 路径，在 `t=0` 与 `t=T` 各用同一组 5 个显式解码 seed，温度 0.6、top-p 0.95，最多 128 个显式 token。400 对解码中，`t=0` 为 155/400，`t=T` 为 156/400。两端均正确 148 对，最终改善 8 对（3 题），最终退化 7 对（3 题），均错误 237 对。以题为单位按 V0/V1 分层进行 20,000 次配对 bootstrap，`t=T − t=0` 为 **+0.25 个百分点**，95% 区间为 **[−3.50, +3.75] 个百分点**。

在 `gsm8k_hard:265` 上，`t=0` 的 5 次随机解码均失败，`t=T` 有 1 次答对。同一 seed 的输出从 50 变为正确的 20。该反例足以限定“所有最终正确答案在零步就能读出”的随机解码版本。这里只改变显式解码 seed，外推范围是固定样本和固定 latent 路径。逐题 token 与配对结果见 [分片 0](v1_diagnosis/audit/outputs/shortcut__latent_grpo__0.jsonl) 和 [分片 1](v1_diagnosis/audit/outputs/shortcut__latent_grpo__1.jsonl)。

## 3. 300+ 题验证 [未启动]

用户设定的两项前置条件中，RoPE 的 KV-only 解释未通过，因此本轮只保留复核脚本与原始证据，没有创建 `v1_diagnosis/verified/` 或生成 300+ 题的 ROC-AUC 和 Recovery 数值。

小样本审计结果如下。

- **SFT 4/4。** 原地 mask 相对完整 KV 改善 4 题，退化 0 题，双侧精确配对检验 `p=0.125`。原地 mask 相对连续编号裁剪改善 2 题，退化 0 题，`p=0.50`。这些是按退化结果筛选的探索样本，检验只能描述该配对结果。
- **GRPO 早期正交投影。** [Probe 3D 原始记录](v1_diagnosis/exp_proposals/outputs/probe3d_capability_controlled_915.jsonl) 中，`t=5` 的 `orth_pc1_pure` 为 2/15，原始续推 1/15。成功 seed 完全不重叠，实际有 2 个 seed 改善、1 个 seed 退化，双侧精确配对检验 `p=1.00`。`orth_top1_pure` 同样为 2 改善、1 退化。独立题数为 1，该结果无法估计跨题收益。
- **早期预警。** [Probe 2B 的选样](v1_diagnosis/exp_proposals/probe2_state_attention_features.py#L362) 按最终类别限额抽取，且最低长度为 3 步。它适合展示现象，无法直接提供目标总体的无偏性能估计。下一次扩展应使用预先冻结的 300+ 新题与同题分组，锁定 step 编号、特征、score 方向和主比较。对在固定 landmark 前已退出的轨迹单列覆盖率。按题报告 ROC-AUC、PR-AUC 及区间。干预应在改动前确定入组和随机数，比较同一 prefix、同一 RoPE 和同一预算，并同时报告净准确率差、恢复及正确控制破坏。

## 复现入口

复核与原 Explorer 结果分开保存在 [audit](v1_diagnosis/audit/)。四个 GPU 进程的 allocator 峰值保留显存均低于 2.44 GiB。仓库 14 项测试通过。脚本对已存在的结果路径拒绝追加，重跑时请指定新路径。

```bash
audit_output=$(mktemp -d)
CUDA_VISIBLE_DEVICES=4 ./.conda/bin/python v1_diagnosis/audit/reproduce.py rope --model latent_sft --output "$audit_output/sft_rope.jsonl"
CUDA_VISIBLE_DEVICES=5 ./.conda/bin/python v1_diagnosis/audit/reproduce.py rope --model latent_grpo --output "$audit_output/grpo_rope.jsonl"
CUDA_VISIBLE_DEVICES=6 ./.conda/bin/python v1_diagnosis/audit/reproduce.py shortcut --shard 0 --shards 2 --output "$audit_output/grpo_shortcut_0.jsonl"
CUDA_VISIBLE_DEVICES=7 ./.conda/bin/python v1_diagnosis/audit/reproduce.py shortcut --shard 1 --shards 2 --output "$audit_output/grpo_shortcut_1.jsonl"
```
