# Latent Reasoning 探索性实验 V0 报告

> 完成时间：2026-12-05（Asia/Shanghai）。本报告只使用 `results/` 中的真实推理与干预记录；没有训练、量化、7B+ 模型、付费 API 或模拟数据。

## 结论摘要

1. 两个 checkpoint 都确实执行了连续 embedding 递推，而不是把 argmax token 喂回模型。E0 中实际混合向量的平均有效支持数为 4.01–7.28，且与 Top-1 离散 embedding 的平均 L2 距离为 0.318–0.695。
2. 50 题 E0 上，两模型准确率都约为 50%–52%，是否加入 Gumbel 没有一致的净收益。GRPO 更短但在 GSM8K-Hard 上出现循环/截断；SFT 更慢变、无 E0 截断。
3. E1 的 8 条 GRPO latent 截断轨迹全部错误，末四分之一熵仅 0.036–0.158，相邻 hidden cosine 为 0.99898–0.99958，是明确的“低熵停滞”观察。但跨全部题比较正确/错误会被题目难度和长度混淆；在同题同时有对错路径的子集内，平均熵/余弦差异接近零。
4. E2 的原 RNG 端点在两模型上均 20/20 完整复现。SFT 的 10 对正确路径中，3 对中间插值成功率低于端点、0 对提升；GRPO 的 10 对在全部 alpha 上都是 30/30。后者包含 15/30 个超出两个端点各自 Top-10 支持的中间状态，说明“超出单个 Top-10 支持”本身并不必然导致失败。
5. E3 中，SFT 从头重采样恢复 8/24；25% 位置普通回溯也恢复 8/24，但 75% 位置为 0/24。小随机扰动总体没有优于普通回溯。GRPO 非 Oracle 方法只有 0–1/24 的位置级成功。Oracle-D 对 GRPO 为 3/6，但只覆盖两个存在同题正确分支的失败题，不能与其他方法直接比较，更不是部署方案。
6. 目前最值得继续研究的不是复杂 Sleep 模块，而是两个具体事实：GRPO 的可检测低熵循环，以及 SFT 少数首步状态对插值/续推随机性的敏感性。

## A. 实际完成了什么？

### A.1 来源、环境与规模

| 项目 | 固定版本 |
|---|---|
| Latent-SFT 官方仓库 | commit `13ef4e46e88f980d2bbd45c203163318512f8fd3` |
| Latent-GRPO 官方仓库 | commit `e70deb8ee1a9dc8908ee473f7cafb1e01fd0de93` |
| SFT checkpoint | revision `58e69c152c3b404bd62057f848be20ed57e01fb0` |
| GRPO checkpoint | revision `0db191bfd8240199db894de4de800788c845cb18` |
| 数据 | `DJCheng/Latent-Reasoning-Data` revision `43a07b926711a65efa0a546e555166e99aeff545` |
| 环境 | Python 3.11.13；PyTorch 2.6.0+cu124；Transformers 4.51.1；BF16 |
| 硬件 | 8×RTX 4090 服务器；正式并行任务使用 GPU 6/7，每模型峰值约 2.35 GiB allocated memory |

模型权重已做 safetensors 结构检查与 SHA-256 校验，详见 `reports/assets.json`。第三方源码未修改；项目另写标准 Transformers 可观测引擎。固定 seed `20261204`，50 题由 GSM8K-Aug/GSM8K-Hard/SVAMP/MultiArith 按 13/13/12/12 抽样，划分保存在 `results/split.jsonl`。

- smoke：每模型 5 题×无/有 Gumbel；生成、评分、张量保存、KV prefix 重放和端点续推均通过。
- E0：每模型 50 题×2 个噪声设置，共 200 条。
- E1：每模型 50 题×8 路，共 800 条、7,632 个 latent 状态；每模型另采 2 个样本的中间层。
- E2：每模型 10 对正确路径；每对 5 个 alpha×3 个新 seed，加 2 个原 RNG 端点，共 340 次续推。
- E3：最终跨题选择每模型 8 条失败轨迹；SFT 336、GRPO 318 次生成/续推。最初“按行取前 8 条”导致样本全来自同一道题，已留档到 `results/recovery/initial_nondiverse/`，不进入图表或结论。
- 主 E0–E2 两模型并行墙钟约 4 分 10 秒；修正后的 E3 并行墙钟约 2 分 40 秒。E0+E1 逐轨迹累计模型时间约 SFT 194 秒、GRPO 210 秒。结果目录约 263 MiB。

### A.2 与官方协议的对齐

- `<think>` 和 `</think>` 都是 3 token；latent 停止检查 `</think>` 的首 token 524，显式阶段输入完整结束 marker。
- SFT 无噪声时对原始 Top-10 logits softmax；有噪声时只在该 Top-10 内加入 Gumbel，支持 token 不变。
- GRPO 有噪声时先保留 nucleus（至少原 Top-10），对完整 log-prob 加截断到 `[-1.5, 3]` 的 Gumbel，再选择扰动后的 Top-10；发布低难度 evaluator 默认不开 one-sided noise。
- 保存最后层 hidden、实际输入下一轮的 latent embedding、选择前/后的 Top-10 ID/权重、全词表预测熵、范数、相邻 cosine、RNG 状态、显式 token 和答案。三者没有混用。
- 每步通过 `inputs_embeds` 输入连续向量并更新 KV cache；E2/E3 从同一个重放 prefix cache 实际续推，不是只做离线向量几何。
- SFT 的 `generation_config` 声明 3 个 EOS ID；实现使用完整列表。正确性沿用官方 evaluator 的末数字 fallback，格式错误则独立定义为缺少闭合的 `\boxed{...}`。

与官方发布代码的差异是：GRPO 原 evaluator 使用定制 SGLang，本实验按其采样数学在 Transformers 中实现，以便读取和干预内部状态；显式 token 的 RNG 顺序不保证与 SGLang bitwise 相同。端点 bitwise 复现只证明本实验引擎内部的干预对照成立。

### A.3 E0 基线

| 模型 | Gumbel | 正确 | 准确率 | latent 均长 | explicit 均长 | 总步数 | 秒/题 | 格式错 | latent/explicit 截断 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO | 否 | 26/50 | 52% | 10.04 | 14.02 | 24.06 | 0.541 | 3 | 2 / 3 |
| GRPO | 是 | 26/50 | 52% | 10.22 | 11.02 | 21.24 | 0.477 | 2 | 2 / 2 |
| SFT | 否 | 25/50 | 50% | 10.84 | 6.32 | 17.16 | 0.390 | 0 | 0 / 0 |
| SFT | 是 | 26/50 | 52% | 10.80 | 6.30 | 17.10 | 0.379 | 0 | 0 / 0 |

Gumbel 的逐题变化不是单向的：SFT 有 2 题由错转对、1 题由对转错；GRPO 各 1 题互换。按数据集看，MultiArith 接近天花板（SFT 有噪 11/12，其余设置 12/12），而 GSM8K-Hard 只有 1–3/13。因此总体模型差异不能与难度构成分开解释。

![E0 基线](../figures/01_baseline_comparison.png)

连续计算检查：SFT 无/有噪声的 latent mixture 平均有效支持为 7.28/4.62，GRPO 为 5.34/4.01；对应向量到所选 Top-1 embedding 的平均距离分别为 0.587/0.695 和 0.363/0.318。模型实际接收的是这些混合向量，不是记录用的 argmax ID。

## B. 观察到了哪些真实现象？

### B.1 E1：轨迹长度、熵与稳定性

| 模型 | 结果 | 路径数 | latent 均长 | 路径均熵 | 相邻 hidden cosine | embedding 变化量 |
|---|---|---:|---:|---:|---:|---:|
| SFT | 错 | 194 | 15.30 | 2.401 | 0.654 | 0.683 |
| SFT | 对 | 206 | 7.59 | 2.078 | 0.612 | 0.717 |
| GRPO | 错 | 198 | 10.99 | 2.417 | 0.678 | 0.582 |
| GRPO | 对 | 202 | 4.57 | 2.402 | 0.618 | 0.624 |

全局汇总看，错误路径更长、相邻 cosine 更高、embedding 变化更小，像是“更稳定”。但这主要混入了难题和长路径效应：只在同一道题同时存在正确/错误路径时比较，SFT 的 10 个混合题上错误减正确的 mean cosine 只有 `+0.0025`、mean entropy 为 `-0.0089`；GRPO 只有 2 个混合题，差异也接近零。因此不能声称“错误通常比正确更稳定”。

真正清晰的异常是 GRPO 截断：8/400 条 latent 路径达到 128 步且全部错误，集中在 3 道 GSM8K-Hard。其末四分之一熵为 0.036–0.158、相邻 cosine 为 0.99898–0.99958；其中 `gsm8k_hard:1116` 有 5 条路径反复落到同类状态。这支持“低熵、近重复循环”这一观察，但尚未证明循环是错误的原因。SFT 只有 2/400 条 latent 截断，末段 cosine 约 0.66，不呈现同样的近恒等停滞。

![同题轨迹 PCA](../figures/02_trajectory_pca.png)

PCA 展示 `gsm8k_aug:1004` 的 16 条路径、128 个状态：SFT 为 6 对/2 错，GRPO 为 8 对。二维投影有共享主干和局部分离，但没有用聚类位置推断“推理模块”或因果机制。

![熵曲线](../figures/03_entropy_curves.png)

![相邻 hidden cosine](../figures/04_adjacent_hidden_cosine.png)

曲线横轴使用每条路径的归一化进度，避免绝对后期只剩长错误路径的 survivor bias。

### B.2 E2：正确路径插值

所有 20 个 pair 都在第 0 个 latent embedding 处分叉；共享的是完整文本 prompt/KV cache，没有自然出现“先共享若干 latent step、再分叉”的 pair。原 RNG 下，两模型各 20/20 个端点的 latent 张量和 explicit token 均逐值复现。

新 seed 续推结果：

| 模型 | α=0 | α=.25 | α=.5 | α=.75 | α=1 |
|---|---:|---:|---:|---:|---:|
| SFT | 29/30 | 25/30 | 25/30 | 21/30 | 23/30 |
| GRPO | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |

![alpha 与正确率](../figures/05_interpolation_alpha_accuracy.png)

以每对的 `.25/.5/.75` 平均成功率和两个端点平均相比，SFT 有 3/10 对下降、7/10 不变、0/10 提升。代表例 `gsm8k_aug:1004` 的端点均值为 0.667，中间均值为 0.222，α=.75 为 0/3；两个原始端点本身都正确且原 RNG 完整复现。另 7 对在所有 alpha 下均为 3/3。

GRPO 10 对全部处于天花板；这些 pair 来自 4 个 GSM8K-Aug、3 个 MultiArith、3 个 SVAMP，没有 GSM8K-Hard。SFT pair 也没有 GSM8K-Hard。因此 GRPO 的“插值不敏感”只能解释为此正确-pair 条件子集上的负面结果，不能推广到难题。

Top-10 支持分析使用原始 normalized projection residual；BF16 端点自身 residual 约 0.19%–0.26%，故以 0.5% 作为经验数值底噪。SFT 的每对两条路径具有相同原始 Top-10 支持，30/30 个中间 alpha 都仍在该支持的凸包数值范围内。GRPO 因 Gumbel 后重选 Top-10，6/10 对的 union support 为 11–12；15/30 个中间状态超出两个端点各自的 Top-10 支持，却仍全部答对。当前数据不满足“明显下降且超出支持”这一条件，所以没有追加 Top-10 重投影实验。

![距离与插值成功率](../figures/06_distance_vs_interpolation_success.png)

SFT 中端点距离与中间成功率反而正相关（Spearman ρ=0.809，p=0.0046，n=10），与“距离越大越脆弱”的直觉相反。但 10 对来自不同题，且 7 对为天花板；这是相关性和选择偏差，不是距离的保护作用。GRPO 成功率恒为 1，相关系数无定义。

### B.3 E3：错误恢复与正确轨迹破坏

失败轨迹结果：

| 模型 | 方法 | n | 恢复 | 正确率 | 平均总前向步（含 prefix 重放） | 平均表示变化 |
|---|---|---:|---:|---:|---:|---:|
| SFT | A 从头 | 24 | 8 | 33.3% | 19.92 | — |
| SFT | B 回溯重采样 | 96 | 20 | 20.8% | 19.99 | 0 |
| SFT | C 小扰动 | 96 | 20 | 20.8% | 22.28 | 0.030 |
| SFT | D Oracle 方向 | 24 | 5 | 20.8% | 19.79 | 0.203 |
| GRPO | A 从头 | 24 | 1 | 4.2% | 34.38 | — |
| GRPO | B 回溯重采样 | 96 | 2 | 2.1% | 24.26 | 0 |
| GRPO | C 小扰动 | 96 | 3 | 3.1% | 40.78 | 0.027 |
| GRPO | D Oracle 方向 | 6 | 3 | 50.0% | 18.00 | 0.181 |

D 的分母不同：SFT 的 8 个失败题都有同题正确分支；GRPO 只有 2 个，因此仅 6 次。它只在位置 0 满足共享 prefix 条件。50% 说明某些 GRPO 首个连续输入具有可干预性，但这个条件子集不能与 A/B/C 的 8 题平均直接比较。

按位置看，SFT-B 在 0/25%/50%/75% 的恢复为 7/8/5/0（每格 n=24）；C 为 6/4/7/3。25% 的普通回溯与从头重采样同为 8/24，前向步数也几乎相同，并没有预算优势。GRPO 的 B 各位置为 1/0/1/0，C 为 1/1/0/1。

![恢复位置](../figures/07_recovery_by_position.png)

对原本正确的 4 条控制轨迹，SFT-B 总体保持 43/48，C 保持 41/48；某些位置只有 9/12。GRPO 的 B/C 在本控制样本中都是 48/48。因而干预并非只会帮助失败路径，至少 SFT 上会破坏已有成功。

![方法正确率与成本](../figures/08_method_accuracy_cost.png)

## C. 哪些现象超出了预期？

- 两条正确 SFT 路径的混合确实可能更差，但只发生在 3/10 对；没有观察到 pair-level 提升。
- GRPO 的 15 个“超出两端各自 Top-10 支持”的中间状态全部成功，反驳了“support 外插就必然失效”的简单解释。
- 更大的 SFT 端点距离没有对应更差插值，相关方向反而相反。
- “错误更稳定”只在跨题汇总和 8 条 GRPO 截断循环中明显；同题对错比较基本消失，说明原始全局差异高度混杂。
- SFT 的简单回溯在 25% 可恢复 8/24，但到 75% 完全失败；小扰动没有稳定收益。
- 正确 SFT 轨迹可被无方向的回溯/扰动破坏，表明恢复策略需要先识别何时不应干预。
- GRPO 的 Oracle 首步方向干预在极小条件子集上有效，而随机扰动几乎无效；“方向”可能重要，但证据只有 2 道题。

## D. 如何解释这些现象？

### 直接观察

准确率、长度、熵、cosine、截断、Top-10 residual 和恢复率均由落盘记录直接计算。GRPO 的低熵高 cosine 循环是最强的可重复内部现象。

### 相关性

错误路径整体更长/更稳定、SFT 距离与插值成功率正相关，都可能由题目难度、pair 选择和天花板造成。同题分析削弱了前一个关系；后一个只有 n=10。二者不能作为机制结论。

### 因果干预证据

E2/E3 确实在同一个重放 KV prefix 上输入新连续向量并运行后续模型，且原 RNG 端点 40/40 完整复现。因此“这个输入向量在这个 prefix 下改变了后续成功率”属于因果干预证据。限制是 E2 全部在首个 latent 位置，尚未检验中后段共享 latent prefix。

SFT 三对混合损伤可能来自路径特异的续推 basin，也可能只是端点在新 seed 下本身鲁棒性不同（α=0 为 29/30，α=1 只有 23/30）。当前 3 次/alpha 不足以区分。GRPO 全成功更可能是正确-pair 子集过易，而不是已经证明其隐空间凸性。

### 未验证假设

“低熵循环可通过 Sleep 重组解除”“SFT/GRPO 学到了不同的可组合推理流形”“Oracle 方向可以无监督估计”都尚未验证。V0 不把这些现象命名为 Sleep，也不据此设计复杂模块。

## E. 下一轮值得开展什么实验？

1. **强制共享 latent prefix 后再分支。** 对 6–8 道同题有对错路径的题，在 25%/50%/75% 位置固定同一 prefix 与 cache，从该处切换 RNG 采 16 路。这样直接回答“何时开始分叉”，修复本轮全部在 step 0 分叉的限制。
2. **只复核 3 个 SFT 敏感 pair。** 每个 alpha 增至 20 个 seed，并对调 A/B 方向、匹配端点续推 seed，估计置信区间和端点自身成功率。当前 SFT 状态仍在共同 Top-10 凸包，重投影没有意义；GRPO 虽有 support 外状态却无下降，也暂不需要重投影。
3. **针对 8 条 GRPO 停滞轨迹做低成本逃逸。** 以 `entropy<0.2` 且连续 3 步 `cosine>0.995` 为触发器，在首次触发处比较普通重采样、同尺度扰动和回到触发前 2/4 步；严格匹配前向预算。该实验直接由真实循环现象产生，比先造通用 Sleep 框架更有信息量。

## 证据与复现入口

- 精确 revision、权重哈希：`reports/assets.json`
- 官方代码审计：`reports/protocol_audit.md`
- 环境、命令和修正记录：`docs/dev_log.md`
- 固定数据划分：`results/split.jsonl`
- E0/E1/E2/E3 逐条结果：`results/baseline/`、`trajectories/`、`interpolation/`、`recovery/`
- BF16 hidden/latent、Top-K 与 RNG：各阶段 `tensors/` 下的 `.pt`
- E2 prefix BF16 KV cache：`results/interpolation/prefix_states/`

原始阈值为 `1e-4` 的 E2 布尔标记因低于 BF16/SLSQP 数值底噪而作废，原文件保存在 `results/interpolation/threshold_1e-4_original/`；正式 JSONL 由 `scripts/migrate_interpolation_support_threshold.py` 依据未改动的 raw residual 重算为 0.5% 阈值。所有答案、随机种子和续推结果保持不变。
