# Implementation — Latent Reasoning 探索性实验 V0

## Directory Tree

```text
latent_sleep/                 # 可观测 Transformers 解码与干预核心
  data.py                     # 官方数据读取、固定抽样、答案验证
  engine.py                   # latent/text 两阶段逐步解码、KV cache 与 RNG 状态
  experiments.py              # E0–E3、断点续跑、逐题结果落盘
  analysis.py                 # 汇总、PCA、曲线、报告数据表
configs/v0.yaml               # 模型、数据、采样、规模和资源参数
scripts/download_assets.py    # 固定 revision 下载模型与官方数据
scripts/run_experiments.py    # smoke/full/E0/E1/E2/E3 入口
scripts/analyze_results.py    # 真实数据图表与中文报告入口
scripts/migrate_interpolation_support_threshold.py # E2 residual 阈值可追溯迁移
tests/                        # 数据、采样与端点复现的快速测试
results/                      # JSONL 指标和必要 PT 表征，支持续跑
figures/                      # 由 results 生成的 PNG
reports/exploratory_report.md # 最终探索性报告
reports/generated_summary.md  # 可重复生成的自动汇总
```

## File Responsibilities

| 文件 | 主要职责 |
|---|---|
| `latent_sleep/data.py` | 统一官方 JSONL schema；按数据集固定采样；数值答案抽取、规范化和评分。 |
| `latent_sleep/engine.py` | 加载冻结 BF16 模型；显式区分 hidden/logits/latent embedding；逐步维护 KV cache；捕获 RNG；从给定连续 embedding 续推。 |
| `latent_sleep/experiments.py` | 编排 E0–E3，JSONL 去重键实现断点续跑，保存逐步标量和必要的半精度张量。 |
| `latent_sleep/analysis.py` | 汇总真实样本，计算 PCA/相关性/恢复率，并生成八类图表和报告表格。 |
| `scripts/*.py` | 命令行参数、配置加载和失败退出；不承载核心算法。 |

## Core APIs

### `latent_sleep.data`

- `load_jsonl(path: Path) -> list[dict]`：UTF-8 严格读取。
- `build_split(dataset_paths: dict[str, Path], n_total: int, seed: int) -> list[Problem]`：按数据集尽量均衡抽样并保留源索引。
- `extract_answer(text: str) -> str` 与 `is_correct(prediction: str, gold: str) -> bool`：兼容 `\\boxed{}`、`####` 和末尾数值；`has_boxed_answer` 独立检查格式。

### `latent_sleep.engine`

- `LatentEngine(model_path, device, dtype)`：标准 Transformers 模型，参数 `requires_grad=False`；Top-K 等生成参数由 `GenerationSettings` 提供。
- `build_prompt(problem: str) -> Tensor`：使用 checkpoint chat template，确保只出现一个 `<think>` 起始标记。
- `generate(problem, seed, settings, capture_layers=False) -> Trace`：先 latent、后 explicit，逐步保存末层 hidden、实际下一轮 latent embedding、Top-K、熵、范数、相邻余弦、计时和显存。
- `replay_prefix(problem, latent_inputs, stop_before) -> PrefixState`：确定性重放并返回严格一致的 KV cache/attention mask。
- `continue_from_embedding(prefix_state, embedding, seed_or_rng_state, settings) -> Trace`：真实前向续推，不做离线向量代理。

### `latent_sleep.experiments`

- `run_e0(...)`：两模型、noise on/off 的单路径基线。
- `run_e1(...)`：每题 8 条路径，少量代表样本采中间层；张量按题/模型落盘。
- `run_e2(...)`：筛选同题两条正确且表征不同的路径；共享前缀首分叉处 alpha 插值；端点原 RNG 与新 seed 分开统计。
- `run_e3(...)`：仅在 E2 端点复现通过后，跨不同题选择失败轨迹，在 0/25/50/75% 位置比较 A–D，统一续推次数并记录前向步数。

### `latent_sleep.analysis`

- `load_tables(results_root) -> dict[str, DataFrame]`：只消费已落盘结果。
- `make_figures(tables, out_dir) -> list[Path]`：标题/图注含真实 n；无足够样本时生成说明文件而非趋势图。
- `write_report(root, tables, figures)`：写入可重复生成的 `generated_summary.md`；经代表案例审计的完整解释保存在 `exploratory_report.md`。

## Data and Result Formats

- `results/split.jsonl`：`problem_id,dataset,source_index,problem,gold`。
- E0/E1 JSONL：每行一条轨迹，含模型 revision、seed、noise 参数、答案、correct、latent/explicit/total steps、耗时、峰值显存、截断/格式标记和逐步标量数组。
- 表征 PT：`hidden_last [L,H]`、`latent_input [L,H]` 为 CPU BF16（与实际输入逐值一致），`topk_ids [L,K]`、`topk_weights [L,K]`；中间层仅代表样本。
- E2/E3 JSONL：包含来源轨迹、干预位置、alpha/方法、距离、端点类型、seed/RNG 模式、结果、前向步数和 Top-10 支持 residual；E2 另存共享前缀 BF16 KV cache 供审计/复现。V0 未触发“下降且支持外”条件，因此没有执行支持集重投影。

## Implementation Order

1. 固定外部 revision、环境和数据 split。
2. 实现数据/评分与可观测解码器；完成 5 题推理、评分、表征提取和一次状态干预 smoke。
3. 运行 E0/E1；用真实正确/错误轨迹驱动 E2 配对。
4. 端点复现通过后运行 E2；再开启小规模 E3。
5. 汇总真实数据、生成图表和中文报告；记录未完成项及原因。

## V1 Incremental Implementation

### Canonical paths

- 配置：`configs/v1.yaml`。
- 代码：复用 `latent_sleep/engine.py`、`data.py`；新增 `latent_sleep/v1.py` 与 `latent_sleep/v1_analysis.py`。
- 入口：`scripts/run_v1.py`、`scripts/analyze_v1.py`。
- 结果：`results/v1/{diagnostics,cold_stop,expanded,layerwise,escape,sft_interpolation}/`；所有 JSONL 使用稳定去重键断点续跑。
- 图表：`figures/v1/`；报告继续更新 canonical `reports/exploratory_report.md`。

### Engine extensions

- `PrefixState` 增加 prefix 最后位置的 logits；`replay_prefix` 在任意 latent 输入前返回严格 cache、位置和 logits。
- `diagnose(...)` 用原 seed 重放轨迹，流式计算 Top-1/概率、结束 token 概率与 rank、全词表 entropy、相邻分布 JS、hidden/embedding 相对 L2、KV 长度与位置；保留扰动前后 Top-10，不落盘完整词表分布。
- `force_end_from_prefix(...)` 从同一 cache 输入完整 `</think>` 并按配对 seed 生成答案。
- `continue_discrete_reasoning(...)` 为 E1-E smoke：从 trigger cache 以离散 token 继续，遇到结束 marker 后进入正常答案；若多 token marker 或模型协议使其不可靠，记录失败而不替换主方法。
- `layerwise_diagnose(...)` 对每层 hidden 应用模型最终 RMSNorm 与 LM head 作为 logit lens，记录层熵、Top-1、与最终层 Top-K 重合、JS 和逐层相邻步 cosine。

### V1 experiments

- E0 从 V0 `truncated_latent=true` 的 8 条 GRPO E1 轨迹读取问题/seed/tensor，固定 RNG 重放并逐值校验 latent/explicit 端点；分析 lag 1–16 周期与停滞边界。
- E1 在 entropy-only 与联合规则的首次触发点比较原轨迹、Cold Stop、联合停止、相对 trigger 的 `-4/0/+4/+16` 强制结束及离散思考 smoke；每状态 5 个配对 seed。
- E2 新建 40 道未出现在 V0 的 GSM8K-Hard split，固定 30 development/10 held-out validation；另取每个低难度数据集 4 题。每题/模型/协议 16 路。`official` 分别使用 SFT/GRPO 官方噪声实现，`unified_topk` 两模型都使用 SFT-style 原 Top-10 Gumbel。
- E2 计算题级 Pass@1/2/4/8/16、正确次数、答案多样性、全对/全错/混合、截断、停滞题数与停滞 step 占比；不确定性按题 bootstrap。
- E3 选择正常正确、普通错误、停滞前和停滞中状态做逐层诊断。LED-inspired 干预由“中间层候选差异明确”门槛控制，不预先实现。
- E4 从同一 trigger prefix 比较原续推、原 Gumbel、高 latent temperature、embedding 扰动、回溯 2/4 步、条件性 LED 和 Cold Stop；配对 seed、匹配剩余预算并加入正确控制。
- 支线在主线后将 V0 3 个敏感 pair 与少量不敏感 pair 扩为 20 seed/alpha，并用强制共享 latent prefix 研究中途分支。

### Evidence gates

- E0 重放若不能逐值复现，停止依赖该轨迹的配对干预并记录引擎差异。
- 官方 GRPO SGLang 复核只有在其固定 commit 与依赖可运行时才称为官方实现；单步数学对照必须标为 protocol check，不冒充完整复现。
- Cold Stop 原论文的 entropy 口径与本实验全词表 entropy 分开记录。
- E3 中间层高熵只算诊断信号；只有实际续推改善才算可利用探索信息。
- held-out validation 不参与阈值、层、温度或扰动强度选择。

### Background GPU dispatcher

- `scripts/gpu_dispatcher.py` 每轮重新读取 `configs/gpu_queue.yaml`，后续追加任务无需重启守护进程。
- GPU 仅在连续两轮检测均满足“无 CUDA compute PID、显存低于 1 GiB、利用率低于 10%”时视为空闲；一个调度任务独占一张物理 GPU。
- 每个任务声明稳定 ID、argv、依赖 marker、成功 marker、日志、重试次数和优先级；状态原子写入 `results/v1/scheduler/state.json`。
- 任务以 `CUDA_VISIBLE_DEVICES=<physical id>` 启动。调度器不向未登记进程发送信号；失败任务保留日志，并只在上限内重试。
- E3 拆分为 8 个独立的 `(model, protocol, shard)` 任务，每个 shard 写独立 JSONL，避免并发追加冲突。

### E3 layerwise replay details

- 每个 model/protocol 从 development split 选择最多 4 个正常正确题、4 个正常结束但错误题，以及最多 8 个独立停滞题（每题一条轨迹）。
- 使用原 seed 和 settings 重放；显式文本与 latent 长度必须精确一致。存在已保存 BF16 embedding 时，另做逐值复现检查。
- 普通轨迹检查 25%、50%、75% 和最终 latent 位置；停滞轨迹检查 trigger−4、trigger、trigger+4、trigger+16，裁剪并去重。
- 将 `hidden_states[1:]` 视为 Transformer 层输出；中间层先通过 checkpoint 最终 RMSNorm，已经归一化的最终层直接接 LM head。
- 每层记录 entropy、Top-1 概率/token、与最终层 Top-10 重合、对最终层分布的 JS，以及相邻推理步 hidden cosine。中间层高熵仅作为诊断信号。

### V1 独立复核

- 在原始 Probe 的同一前缀上独立控制 KV 可见性、物理 cache 长度和新 token 的 RoPE 坐标。用原地 mask、物理裁剪并保持坐标、物理裁剪并连续编号、mask dummy padding 复核同一样本。
- GRPO 复跑固定的 80 道 path-0 census，比较分段与整段 prefill。prompt 只含题目与固定指令，greedy 与固定种子的配对随机解码均保存原始 token，再分别按仓库评分器和严格数值规则评分。
- 保存证据到 `v1_diagnosis/audit/`。复核阶段每个进程 CUDA allocator 上限为 0.25，不读取留出题轨迹用于推理或选参。只有两项前置复核均通过才进入 300+ 题验证。

### V1 冻结队列扩展

- 用户现已独立授权严格 Forced Exit 摸底和 3A 的坐标控制。两项执行协议和结果写入 `v1_diagnosis/verified/`，详情见该目录 README。
- 首先冻结 300 道新题和逐题 seed。两模型逐题记录相同 landmark，区分 Type-1 与 Type-2。3A 对照固定原 prefix 上的可见性、投影、cooling 和后续 RoPE。

