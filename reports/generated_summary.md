# Latent Reasoning 探索性实验 V0 报告

> 本报告由已落盘的真实实验记录生成；缺失图表不会用模拟数据补齐。

## A. 实际完成了什么？

- 资源：NVIDIA GeForce RTX 4090；PyTorch 2.6.0+cu124；Transformers 4.51.1；CUDA runtime 12.4。
- E0 轨迹数：200；E1 轨迹数：800；E2 续推数：340；E3 续推数：654。
- 模型权重冻结并以 BF16 推理；没有训练、量化、7B+ 模型或付费 API。

### E0 汇总

| model       | noise   |   n |   accuracy |   latent_steps |   explicit_tokens |   seconds |
|:------------|:--------|----:|-----------:|---------------:|------------------:|----------:|
| latent_grpo | False   |  50 |       0.52 |          10.04 |             14.02 |  0.54052  |
| latent_grpo | True    |  50 |       0.52 |          10.22 |             11.02 |  0.477387 |
| latent_sft  | False   |  50 |       0.5  |          10.84 |              6.32 |  0.389689 |
| latent_sft  | True    |  50 |       0.52 |          10.8  |              6.3  |  0.379244 |

## B. 观察到了哪些真实现象？

### E1 正确/错误轨迹描述

| model       | correct   |   n |   latent_steps |
|:------------|:----------|----:|---------------:|
| latent_grpo | False     | 198 |       10.9899  |
| latent_grpo | True      | 202 |        4.56931 |
| latent_sft  | False     | 194 |       15.3041  |
| latent_sft  | True      | 206 |        7.59223 |

- E2 原始 RNG 端点答案复现率：1.000（`nan` 表示没有满足门槛的端点记录）。
- PCA 只描述轨迹几何，不作为推理机制证据。

## C. 哪些现象超出了预期？

只依据 E2/E3 的真实计数判断混合伤害、混合提升、错误稳定或位置敏感性。样本不足时不下结论；代表案例需回到对应 JSONL/PT 轨迹复核。

## D. 如何解释这些现象？

- 观察：JSONL 中直接计数的正确率、长度、熵、余弦和恢复率。
- 相关性：向量距离、熵或变化幅度与正确性的共同变化，不能单独证明因果。
- 干预证据：E2/E3 在相同前缀 KV cache 下实际输入新连续向量并续推；端点复现是解释插值结果的前提。
- 未验证假设：任何“Sleep”“搜索”“回溯”语义解释；V0 不据此命名内部机制。

## E. 下一轮值得开展什么实验？

1. 仅对端点复现通过且中间 alpha 偏离端点的题，将每 alpha 增至 10 次，确认效应不是 3 次续推的抽样波动。
2. 对最敏感的 2–3 个分叉位置，比较直接插值与 Top-10 支持重投影；只在直接插值下降且支持残差非零时开展。
3. 对普通回溯 B 已能恢复的失败题细化分叉前后位置，以相同前向预算区分重新采样收益与表示扰动收益。

## Figures

- `figures/01_baseline_comparison.png`
- `figures/02_trajectory_pca.png`
- `figures/03_entropy_curves.png`
- `figures/04_adjacent_hidden_cosine.png`
- `figures/05_interpolation_alpha_accuracy.png`
- `figures/06_distance_vs_interpolation_success.png`
- `figures/07_recovery_by_position.png`
- `figures/08_method_accuracy_cost.png`

## Evidence and Limitations

- 官方 revision 见 `docs/dev_log.md` 与 `reports/assets.json`；逐题结果和必要表征在 `results/`。
- 原始表征以 BF16 CPU tensor 保存，与模型前向实际连续输入逐值一致。
- 样本不足的图表记录在 `figures/INSUFFICIENT_DATA.txt`，没有生成误导趋势。
