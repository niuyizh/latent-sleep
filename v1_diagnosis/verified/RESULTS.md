# V1 冻结 300 题复核结果

两模型各使用同一批 300 道独立新题、一条固定 latent 路径和严格数值 boxed 评分。数据配比、预警方向、分层 bootstrap 和坐标对照的定义见 [冻结方案](README.md)。

## 退化池

| 模型 | 零步正确 | 最终正确 | Type-1 / 全量 | Type-1 / 错题 | Type-2 / 全量 | Type-2 / 错题 |
|---|---:|---:|---:|---:|---:|---:|
| sft | 98/300 (32.67%) | 112/300 (37.33%) | 14/300 (4.67%) | 14/188 (7.45%) | 8/300 (2.67%) | 8/188 (4.26%) |
| grpo | 124/300 (41.33%) | 127/300 (42.33%) | 3/300 (1.00%) | 3/173 (1.73%) | 9/300 (3.00%) | 9/173 (5.20%) |

### 分数据集

| 模型 | 数据 | 题目 | 最终错题 | Type-1 | Type-2 |
|---|---|---:|---:|---:|---:|
| sft | gsm8k_aug | 60 | 34 | 2 | 6 |
| sft | gsm8k_hard | 120 | 112 | 1 | 0 |
| sft | multiarith | 60 | 9 | 5 | 2 |
| sft | svamp | 60 | 33 | 6 | 0 |
| grpo | gsm8k_aug | 60 | 29 | 0 | 5 |
| grpo | gsm8k_hard | 120 | 112 | 0 | 2 |
| grpo | multiarith | 60 | 5 | 2 | 2 |
| grpo | svamp | 60 | 27 | 1 | 0 |

## t=3 预警

- sft 的停滞为 0/300，latent 截断为 2/300。300 题获得 t=3 特征，299 题进入前瞻子集。
- grpo 的停滞为 19/300，latent 截断为 19/300。283 题获得 t=3 特征，277 题进入前瞻子集。

PR-AUC 使用 average precision。方括号为以题为单位分层 bootstrap 的 95% 区间。全队列指标含已结束与已触发规则形成的固定优先级。前瞻子集衡量内部特征在尚未退出或触发的路径上的判别力。

| 模型 | 口径 | 目标 | 阳性 / n | 特征 | ROC-AUC | PR-AUC |
|---|---|---|---:|---|---:|---:|
| sft | full_policy | union | 22/300 | cosine | 0.390 [0.292, 0.492] | 0.059 [0.038, 0.089] |
| sft | full_policy | union | 22/300 | curvature | 0.385 [0.294, 0.482] | 0.057 [0.038, 0.088] |
| sft | full_policy | union | 22/300 | token_entropy | 0.636 [0.533, 0.736] | 0.104 [0.064, 0.182] |
| sft | full_policy | union | 22/300 | attention_entropy | 0.292 [0.202, 0.386] | 0.050 [0.033, 0.075] |
| sft | full_policy | stall | 0/300 | cosine | NA | NA |
| sft | full_policy | stall | 0/300 | curvature | NA | NA |
| sft | full_policy | stall | 0/300 | token_entropy | NA | NA |
| sft | full_policy | stall | 0/300 | attention_entropy | NA | NA |
| sft | full_policy | degradation | 22/300 | cosine | 0.390 [0.292, 0.492] | 0.059 [0.038, 0.089] |
| sft | full_policy | degradation | 22/300 | curvature | 0.385 [0.294, 0.482] | 0.057 [0.038, 0.088] |
| sft | full_policy | degradation | 22/300 | token_entropy | 0.636 [0.533, 0.736] | 0.104 [0.064, 0.182] |
| sft | full_policy | degradation | 22/300 | attention_entropy | 0.292 [0.202, 0.386] | 0.050 [0.033, 0.075] |
| sft | at_risk | union | 22/299 | cosine | 0.388 [0.287, 0.488] | 0.059 [0.038, 0.088] |
| sft | at_risk | union | 22/299 | curvature | 0.383 [0.291, 0.478] | 0.057 [0.038, 0.087] |
| sft | at_risk | union | 22/299 | token_entropy | 0.635 [0.533, 0.733] | 0.104 [0.062, 0.181] |
| sft | at_risk | union | 22/299 | attention_entropy | 0.289 [0.197, 0.386] | 0.050 [0.033, 0.075] |
| sft | at_risk | stall | 0/299 | cosine | NA | NA |
| sft | at_risk | stall | 0/299 | curvature | NA | NA |
| sft | at_risk | stall | 0/299 | token_entropy | NA | NA |
| sft | at_risk | stall | 0/299 | attention_entropy | NA | NA |
| sft | at_risk | degradation | 22/299 | cosine | 0.388 [0.287, 0.488] | 0.059 [0.038, 0.088] |
| sft | at_risk | degradation | 22/299 | curvature | 0.383 [0.291, 0.478] | 0.057 [0.038, 0.087] |
| sft | at_risk | degradation | 22/299 | token_entropy | 0.635 [0.533, 0.733] | 0.104 [0.062, 0.181] |
| sft | at_risk | degradation | 22/299 | attention_entropy | 0.289 [0.197, 0.386] | 0.050 [0.033, 0.075] |
| grpo | full_policy | union | 31/300 | cosine | 0.681 [0.573, 0.779] | 0.209 [0.123, 0.356] |
| grpo | full_policy | union | 31/300 | curvature | 0.659 [0.544, 0.762] | 0.187 [0.115, 0.318] |
| grpo | full_policy | union | 31/300 | token_entropy | 0.508 [0.400, 0.618] | 0.110 [0.071, 0.177] |
| grpo | full_policy | union | 31/300 | attention_entropy | 0.676 [0.569, 0.771] | 0.190 [0.116, 0.312] |
| grpo | full_policy | stall | 19/300 | cosine | 0.781 [0.669, 0.878] | 0.210 [0.107, 0.406] |
| grpo | full_policy | stall | 19/300 | curvature | 0.806 [0.709, 0.886] | 0.191 [0.107, 0.357] |
| grpo | full_policy | stall | 19/300 | token_entropy | 0.428 [0.294, 0.572] | 0.058 [0.035, 0.107] |
| grpo | full_policy | stall | 19/300 | attention_entropy | 0.798 [0.696, 0.884] | 0.197 [0.108, 0.359] |
| grpo | full_policy | degradation | 12/300 | cosine | 0.504 [0.352, 0.658] | 0.043 [0.023, 0.095] |
| grpo | full_policy | degradation | 12/300 | curvature | 0.412 [0.260, 0.578] | 0.037 [0.020, 0.085] |
| grpo | full_policy | degradation | 12/300 | token_entropy | 0.632 [0.470, 0.778] | 0.064 [0.032, 0.146] |
| grpo | full_policy | degradation | 12/300 | attention_entropy | 0.464 [0.311, 0.615] | 0.038 [0.021, 0.071] |
| grpo | at_risk | union | 30/277 | cosine | 0.676 [0.573, 0.777] | 0.212 [0.127, 0.360] |
| grpo | at_risk | union | 30/277 | curvature | 0.651 [0.539, 0.754] | 0.190 [0.119, 0.322] |
| grpo | at_risk | union | 30/277 | token_entropy | 0.481 [0.365, 0.598] | 0.110 [0.073, 0.178] |
| grpo | at_risk | union | 30/277 | attention_entropy | 0.670 [0.565, 0.769] | 0.193 [0.122, 0.318] |
| grpo | at_risk | stall | 19/277 | cosine | 0.761 [0.641, 0.865] | 0.210 [0.108, 0.399] |
| grpo | at_risk | stall | 19/277 | curvature | 0.788 [0.688, 0.874] | 0.191 [0.108, 0.355] |
| grpo | at_risk | stall | 19/277 | token_entropy | 0.377 [0.233, 0.525] | 0.058 [0.036, 0.104] |
| grpo | at_risk | stall | 19/277 | attention_entropy | 0.779 [0.674, 0.877] | 0.197 [0.109, 0.355] |
| grpo | at_risk | degradation | 11/277 | cosine | 0.509 [0.356, 0.668] | 0.044 [0.022, 0.101] |
| grpo | at_risk | degradation | 11/277 | curvature | 0.400 [0.233, 0.575] | 0.036 [0.018, 0.089] |
| grpo | at_risk | degradation | 11/277 | token_entropy | 0.660 [0.521, 0.795] | 0.067 [0.033, 0.154] |
| grpo | at_risk | degradation | 11/277 | attention_entropy | 0.462 [0.310, 0.621] | 0.038 [0.020, 0.073] |

## 3A 坐标控制

13 条来源轨迹、10 道独立题、每组 39 次配对续推。自然结束要求未屏蔽前的 Top-1 为结束 marker 首 token。降温诱发终止另列。只有标记为 reset 的物理裁剪组改变 RoPE。

| 条件 | 自然结束 | 执行策略时结束 | 降温诱发 | 续推触发停滞 |
|---|---:|---:|---:|---:|
| full_raw | 0/39 | 0/39 | 0/39 | 39/39 |
| full_pc1 | 2/39 | 2/39 | 0/39 | 31/39 |
| mask_raw | 12/39 | 12/39 | 0/39 | 26/39 |
| mask_pc1 | 13/39 | 13/39 | 0/39 | 9/39 |
| full_pc1_cool3 | 2/39 | 2/39 | 0/39 | 30/39 |
| mask_pc1_cool3 | 16/39 | 24/39 | 8/39 | 4/39 |
| crop_pc1_same_rope | 15/39 | 15/39 | 0/39 | 8/39 |
| crop_pc1_reset_rope | 14/39 | 14/39 | 0/39 | 13/39 |

差值用题级等加权计算，所有共享题号的来源和 seed 共同重采样。以下区间与双侧符号检验均按题。检验为单个已列对照的描述性结果。

| 配对对照 | 配对增益 / 损失 | 题级变化和 95% 区间（百分点） | p |
|---|---:|---:|---:|
| mask_pc1 vs full_raw | 13 / 0 | +35.00 [+13.33, +60.00] | 0.062 |
| mask_pc1 vs full_pc1 | 11 / 0 | +31.67 [+11.67, +55.00] | 0.062 |
| mask_pc1 vs mask_raw | 6 / 5 | +1.67 [-20.00, +23.33] | 1.000 |
| mask_raw vs full_raw | 12 / 0 | +33.33 [+16.67, +50.00] | 0.016 |
| full_pc1 vs full_raw | 2 / 0 | +3.33 [+0.00, +10.00] | 1.000 |
| mask_pc1_cool3 vs full_pc1_cool3 | 14 / 0 | +40.00 [+18.33, +63.33] | 0.016 |
| mask_pc1_cool3 vs mask_pc1 | 4 / 1 | +8.33 [-3.33, +20.00] | 0.375 |
| crop_pc1_same_rope vs mask_pc1 | 3 / 1 | +6.67 [-6.67, +20.00] | 0.625 |
| crop_pc1_reset_rope vs crop_pc1_same_rope | 4 / 5 | -3.33 [-30.00, +20.00] | 1.000 |

主比较中，保持 RoPE 和投影时添加 mask 的题级变化为 +31.67 个百分点。联合干预相对于完整 KV 原输入为 +35.00 个百分点。前者的区间完全高于 0。配对量仅覆盖这批已停滞的开发集来源。

自然终止指标衡量逃逸。该组复跑只采集 latent 终止和停滞，未测最终正确恢复。
