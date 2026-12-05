# Dev Log — Latent Reasoning 探索性实验 V0

> 创建时间：2026-12-04 | 最后更新：2026-12-04 23:30 CST  
> 关联实现指南：`docs/implementation.md`  
> 本文件只追加，不删除；代码或协议变化均追加记录。

## Project Overview

| 项目 | 内容 |
|---|---|
| 研究方向 | 连续隐空间推理轨迹、插值与错误恢复 |
| 实现策略 | 保留官方仓库，另建标准 Transformers 可观测推理器 |
| 框架 | Python 3.11 / PyTorch 2.6 / Transformers 4.51 |
| Git | 本地仓库；数据、权重、大张量和日志不跟踪 |

## Progress

| 模块 | 文件 | 状态 | 时间 | 备注 |
|---|---|---|---|---|
| 环境与协议 | `docs/*`, `configs/v0.yaml` | 🔄 WIP | 2026-12-04 | 环境安装中 |
| 数据 | `latent_sleep/data.py` | ⬜ TODO | — | |
| 推理器 | `latent_sleep/engine.py` | ⬜ TODO | — | |
| 实验 | `latent_sleep/experiments.py` | ⬜ TODO | — | |
| 分析 | `latent_sleep/analysis.py` | ⬜ TODO | — | |
| 入口与测试 | `scripts/*`, `tests/*` | ⬜ TODO | — | |
| 真实实验 | E0–E3 | ⬜ TODO | — | 先 5 题 smoke |
| 报告 | `reports/exploratory_report.md` | ⬜ TODO | — | |

## Log Entries

### 2026-12-04 23:23 CST — 环境与资源预检

- 检测到 8 张 RTX 4090（每卡约 48 GiB）；GPU 3/4 各约 42 GiB 可用，但有既有约 6 GiB 任务。
- 主存 503 GiB；`/nfs-data2` 可用 5.4 TiB；系统驱动 580.173.02，CUDA 13.0。
- 选择项目内 Python 3.11.13 环境；不终止任何既有进程。

### 2026-12-04 23:27 CST — 固定官方来源

- Latent-SFT commit：`13ef4e46e88f980d2bbd45c203163318512f8fd3`。
- Latent-GRPO commit：`e70deb8ee1a9dc8908ee473f7cafb1e01fd0de93`。
- SFT checkpoint revision：`58e69c152c3b404bd62057f848be20ed57e01fb0`。
- GRPO checkpoint revision：`0db191bfd8240199db894de4de800788c845cb18`。
- 官方 GRPO 数据仓库只含 GSM8K-Aug/Math-500；其余三个低难度集合存在作者的 `Latent-Reasoning-Data` 仓库，固定 revision `43a07b926711a65efa0a546e555166e99aeff545`。

### 2026-12-04 23:30 CST — 实现边界

- 官方 HF 生成函数确认 Top-10 加权、Gumbel 加入点、`inputs_embeds` 和 KV cache 更新方式。
- 第三方代码保持原样；项目实现只增加观测、严格前缀重放、端点 RNG 复现和实际续推。
- 当前无阻塞；依赖和模型下载完成后开始 smoke。

### 2026-12-04 23:42 CST — 核心实现与本地测试

- 新增 `latent_sleep/data.py`、`engine.py`、`experiments.py`、`analysis.py` 及三个 CLI 入口。
- 数据抽样和答案评分测试通过：`2 passed`；静态编译和 `git diff --check` 通过。
- 一次不带路径限制的 `pytest` 收集了 `third_party/` 中 SGLang/verl 的完整上游测试，因本环境未安装训练/服务栈产生 390 个收集错误；这些不是本项目测试。新增 `pytest.ini` 将验证范围固定为 `tests/`，不为本次冻结推理安装无关依赖。
- PyTorch 实测版本 `2.6.0+cu124`，CUDA 可用，GPU 为 RTX 4090。

## Progress Snapshot — 2026-12-04 23:42 CST

| 模块 | 状态 | 验证 |
|---|---|---|
| 环境与协议 | ✅ Done | 独立环境、固定 revision、数据完整 |
| 数据与评分 | ✅ Done | 2 个单元测试通过 |
| 可观测推理器 | 🔄 WIP | 等待权重完成后 GPU 验证 |
| E0–E3 编排 | 🔄 WIP | 静态编译通过，待 smoke |
| 分析与报告 | ✅ Done | 空结果时正确拒绝生成误导图 |

### 2026-12-04 23:46 CST — Tokenizer 协议修正

- 实测两个 checkpoint 的 `<think>` 均编码为 `[14023, 771, 29]`，`</think>` 均编码为 `[524, 27963, 29]`，不是单 token。
- 与官方实现一致：prompt 保留完整 `<think>`；latent 停止条件检查 `</think>` 首 token 524；文本阶段输入完整三个结束 token。
- 修正发生在 GPU smoke 前，尚未产生需要废弃的实验数据。

### 2026-12-04 23:50 CST — 端点复现精度

- 原始 latent embedding 与 hidden state 改为 BF16 落盘；此前设计中的 FP16 会对 BF16 输入产生二次舍入，可能破坏原 RNG 的严格端点复现。
- Top-K 概率保留 FP16 用于分析；实际续推直接使用保存的 BF16 embedding。

### 2026-12-05 10:47 CST — 权重校验与真实 smoke

- SFT/GRPO safetensors 完整下载并通过结构检查；SHA-256 分别为 `1c1e55...392f`、`ab6dcd...9833`。
- 两模型单题 BF16 推理成功，峰值显存约 2.35 GiB；从第 3 个 latent 输入重放时，后续 BF16 latent、explicit token 和答案逐值一致。
- 5 题 smoke：SFT 无/有噪 3/5、2/5，GRPO 3/5、3/5；两模型 smoke `full_reproduced=true`。

### 2026-12-05 10:57 CST — E0–E3 完成与协议修正

- 完成 E0 200、E1 800、E2 340 条；E2 两模型原 RNG 端点均 20/20 完整复现。
- 初版 E3 按轨迹行选择失败样本，8 条全部来自 `gsm8k_hard:286`。该结果移入 `results/recovery/initial_nondiverse/`，修正为跨题选择后重跑；最终 SFT 336、GRPO 318 条。
- Top-10 convex projection 的 BF16/SLSQP 端点 residual 约 0.2%，原 `1e-4` 布尔阈值无效。保留原 JSONL，依据 raw residual 迁移为 0.5% 阈值；答案和续推结果未变。
- 熵/余弦图改用归一化轨迹进度，避免绝对后期 survivor bias；成本图按模型拆分并标明各组真实 n。

### 2026-12-05 11:10 CST — 最终验证与报告

- 8/8 张要求图已生成；`pytest` 为 `7 passed`，`py_compile` 与 `git diff --check` 通过。
- 中文报告已补充具体分母、代表案例、负面结果、相关性/干预/假设边界和 3 个低成本后续实验。
- 自动汇总改写入 `reports/generated_summary.md`，避免刷新图表时覆盖经证据复核的 `reports/exploratory_report.md`。

### 2026-12-05 — V1 迭代 #1：诊断范围与实现协议

**改动原因**：V0 在 8 条 GRPO 截断轨迹中观察到末段 entropy `0.036–0.158`、adjacent cosine `0.99898–0.99958`，但尚未区分终止失败、预测坍塌和连续状态循环。

**改动内容**：
- `docs/user_requirements.md`：记录 V1 E0–E4、40 题扩展、held-out 与支线约束。
- `docs/implementation.md`：增加诊断重放、Cold Stop、离散切换、题级 Pass@k、逐层 logit lens 和条件性 LED 实现说明。

**预期效果**：先以严格重放确认停滞机制和强制结束收益，再决定是否值得实现中间层逃逸；避免直接构造完整 Sleep 框架。

**文档同步**：idea_report.md 不存在且本轮由用户直接确认实验设计 | implementation.md 是 | configs/ 待实现。

### 2026-12-05 — V1 迭代 #1：固定配置

**改动原因**：将用户给定的停滞阈值、配对次数、40+10 split 和统一采样协议从实现代码中分离，支持断点续跑与审计。

**改动内容**：
- `configs/v1.yaml`：固定 raw entropy `<0.2`、cosine `>0.995` 连续 3 步；记录 Soft Thinking temperature=0.6 与论文代码默认连续 256 步的不同口径；E1 每状态 5 次；E2 40 道难题、10 道 held-out、每题 16 路及两套协议。

**预期效果**：阈值不在已有 8 条轨迹上调整，held-out 不参与方法选择。

**文档同步**：implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #1：任意 prefix 强制结束接口

**改动原因**：Cold Stop 必须从触发位置的相同 KV cache 直接输入完整结束 marker，不能重新运行整题或只离线修改向量。

**改动内容**：
- `latent_sleep/engine.py`：`PrefixState` 保存 prefix logits；`replay_prefix` 返回该位置真实 logits；新增 `force_end_from_prefix`，用配对 seed 生成显式答案并记录时间、显存、格式和正确性。

**预期效果**：E1 的强制结束组只改变终止动作，prefix 与上下文保持一致。

**文档同步**：implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #1：E0/E1 诊断与干预实现

**改动原因**：V0 张量缺少 Top-1 概率、结束 token rank、分布 JS、相对 L2、KV 位置和温度缩放 entropy，且没有相同 prefix 的 Cold Stop 接口编排。

**改动内容**：
- `latent_sleep/v1.py`：新增原 RNG 严格诊断重放、raw/t=0.6 entropy、全分布 JS、结束概率/rank、Gumbel 前后 Top-10、lag 1–16 周期、触发检测、离散 token smoke、V1-E0/E1 断点续跑。
- E1 用同一题/trace/trial seed 对比正常续推、t=0.6 Cold Stop、联合停止、trigger `-4/0/+4/+16` 强制结束；离散切换先限 1 条异常轨迹。

**预期效果**：先确认 8 条异常轨迹能逐值复现，再将“节省计算”和“恢复正确”分开计数。

**文档同步**：implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #1：诊断指标测试与入口

**改动原因**：E0/E1 需要可恢复运行，并防止 JS、连续触发位置与周期性指标的实现错误污染机制结论。

**改动内容**：
- `tests/test_v1_metrics.py`：覆盖 JS 恒等/对称性、连续 3 步触发末位置和二周期检测。
- `scripts/run_v1.py`：增加 `e0/e1/e0e1` 断点续跑入口，当前只加载 GRPO checkpoint。

**预期效果**：E0 通过 8/8 严格重放门槛后才能执行 E1。

**文档同步**：implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #1：脚本直接执行路径修复

**问题**：直接执行 `python scripts/run_v1.py` 时，Python 仅将 `scripts/` 放入模块搜索路径，无法导入仓库根目录的 `latent_sleep`。

**修复**：在运行入口中显式加入解析后的项目根目录，不依赖用户预设 `PYTHONPATH`。

**验证**：重新执行 E0 入口，并以 8/8 严格复现作为功能门槛。

**文档同步**：implementation.md 否（仅入口修复） | configs/ 否。

### 2026-12-05 — V1 迭代 #2：扩展采样实现

**改动原因**：验证 8 条既有异常是否能推广到未参与 V0 的题目，并用统一 Top-K 协议区分模型训练差异与采样实现差异。

**改动内容**：
- 固定抽取 40 道未参与 V0 的 GSM8K-Hard（30 development + 10 held-out）及三个低难度集各 4 道 control。
- E2 支持 `official` 与 `unified_topk`、每题 16 路、逐行断点续跑；两模型/两协议使用相同 seed 编排。
- 每步额外记录温度 0.6 后的全词表熵；保存所有停滞轨迹张量，以及每个运行最先出现的少量正常正确/普通错误代表张量。

**预期效果**：以独立题目为统计单位报告 Pass@k、停滞题数/轨迹数、计算占比与正确轨迹误判数；held-out 不用于 E3/E4 方法选择。

**文档同步**：implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #2：E2 官方协议审计修正

**问题**：初版 smoke 将 V0 的显式有噪设置误当作官方评测默认；但 Latent-SFT 与 Latent-GRPO 的低难度官方评测 CLI 均默认 `add_noise=false`。

**修复**：`official` 协议关闭 latent Gumbel；`unified_topk` 对两 checkpoint 启用完全相同的 Top-K Gumbel。初版 8 条 smoke 重命名为 `preaudit_noise`，不纳入正式统计。张量文件名加入 seed/smoke 后缀，防止 smoke 与正式结果相互覆盖。

**官方引擎状态**：独立环境不含定制 `sglang`、`flashinfer`、`ray`、`verl`；官方 README 要求单独构建兼容栈且 FlashAttention 可能编译，不在已验证 V1 环境中临时混装。保留官方源码/commit，并完成参数、停止 token 与单步构造协议对照。

**验证**：重新执行四个 model/protocol smoke，核对设置序列化与每步数组长度。

**文档同步**：implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #2：E2 tmux 作业入口

**改动原因**：正式 E2 共 3,328 条轨迹，适合验证 smoke 后脱离前台运行。

**改动内容**：`scripts/run_v1_e2_tmux.sh` 在指定单卡上顺序执行两模型×两协议，沿用 JSONL 断点续跑，并仅在四组均成功后写入 `E2_COMPLETE`。

**预期效果**：会话退出不影响实验；日志记录每组开始/结束，失败时因 `set -e` 不写完成标记。

**文档同步**：implementation.md 否（运行编排） | configs/ 否。

### 2026-12-05 — V1 结果 #1：E0/E1 完成，E2 后台运行

**E0**：8/8 截断轨迹严格复现；最后 32 步均持续预测 `-`，结束首 token 概率约 `1.6e-7–1.0e-6`，embedding 晚段相对 L2 仍约 0.85%–5.01%。

**E1**：285 个唯一结果。A 组、两种 Cold Stop、四个相对位置强制结束和离散 smoke 的正确恢复均为 0；t=0.6 Cold Stop 把平均总前向步数从 258.0 降至 22.6，并将格式错误从 40/40 降至 0/40。结论是节省计算而非恢复正确。

**E2**：四协议 smoke 通过后，正式作业已在 tmux `latent_v1_e2` 使用 GPU 7 启动。首次抽检 66 条记录无重复 key、字段/数组长度/协议设置均通过；`E2_COMPLETE` 只在 3,328 条四组作业全部成功后写入。

**产物**：`reports/v1_interim_status.md`。

**文档同步**：exploratory_report.md 暂不合并（E2 未完成） | implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #3：E3 逐层诊断并行实现

**改动原因**：E2 已进入后台运行，需要提前准备可在空闲 GPU 上并行执行的下一阶段，并严格避免 held-out 参与方法选择。

**改动内容**：
- `latent_sleep/v1.py`：按独立 development 题选择正常正确、普通错误和停滞代表；固定 RNG 重放并校验显式文本、latent 长度和可用 BF16 embedding；计算各层 entropy、Top-1、Top-10 overlap、JS 与相邻步 cosine。
- `scripts/run_v1.py`：新增 `e3 --shard-index --num-shards`，每个 shard 写独立 JSONL。
- `tests/test_v1_metrics.py`：覆盖停滞相对位置裁剪和普通轨迹归一化位置去重。
- `configs/v1.yaml`：固定最多 8 个独立停滞题及普通轨迹 25%/50%/75%/末位置。

**预期效果**：两模型×两协议×两 shard 共 8 个任务可并行占用真正空闲的 GPU；中间层信号仍只作为 E4 条件证据。

**文档同步**：user_requirements.md 是 | implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #3：8-GPU 空闲调度器

**改动原因**：长实验此前固定串行使用 GPU 7，其他卡稍后释放时无法自动接续任务。

**改动内容**：
- `scripts/gpu_dispatcher.py`：轮询 8 卡 compute PID/显存/利用率，连续空闲确认、任务依赖、物理卡保留、原子状态、日志、有限重试和配置热重载。
- `configs/gpu_queue.yaml`：预排两模型×两协议×两 shard 的 8 个 E3 任务，依赖 `E2_COMPLETE`。
- `tests/test_gpu_dispatcher.py`：验证有任意 compute PID 时绝不判空，并验证显存/利用率阈值边界。

**安全边界**：调度器不发送 kill/signal；仅启动并跟踪自己的子进程。当前已有其他用户 CUDA PID 的 GPU 0–6 即使有空余显存也不会领取。

**预期效果**：任一物理卡真正空闲两轮后自动开始最高优先级 eligible job；队列新增 E4/支线任务时无需重启。

**文档同步**：user_requirements.md 是 | implementation.md 是 | configs/ 是。

### 2026-12-05 — V1 迭代 #3：E3 shard 断点跳过优化

**改动原因**：调度器重试已完成 shard 时，不应仅跳过 JSON 写入却仍重复进行带全层捕获的轨迹重放。

**改动内容**：E3 在加载模型后、重放轨迹前先由源记录计算目标位置；该候选全部位置已落盘时直接跳过。另加入捕获层步数与源 latent 长度一致性门槛。

**预期效果**：失败重试和手工 smoke 后的正式调度保持幂等，避免重复 GPU 前向。

**文档同步**：implementation.md 否（断点实现修正） | configs/ 否。

### 2026-12-05 — V1 迭代 #4：E4 非 LED 逃逸干预与队列

**改动原因**：E2 development 中 GRPO 官方/统一协议分别有 80/70 条停滞轨迹，且停滞消耗对应 latent steps 的 80.8%/75.2%；SFT 未触发规则。E4 应优先检验 GRPO 的真实逃逸与正确恢复。

**改动内容**：
- `latent_sleep/v1.py`：从独立 development 题选择最多 8 个停滞源和 4 个正确控制；比较 A 原续推、B Gumbel 重采样、C 两档 latent Gumbel temperature、D 三档相对范数 embedding 扰动、E 回溯 2/4 步重采样、G Cold Stop。
- 结果记录逃离近重复、重新停滞、正常结束、正确率、控制破坏、前向步数和 GPU 时间；标准答案只用于末端评分。
- `configs/gpu_queue.yaml`：E3 八个 marker 全部完成后，自动开放 GRPO 两协议×四 shard 的 8 个 E4 任务。

**范围**：LED-inspired 方法未加入该队列，只有 E3 证明确有可用的中间层候选差异后才实现。

**预期效果**：E3 结束后无需人工值守即可继续占用新释放 GPU，同时保持 held-out 不参与方法选择。

**文档同步**：implementation.md 已含 E4 协议 | configs/ 是。

### 2026-12-05 — 迁移快照

- 本仓库记录 V0 和 V1 源码、配置、逐条 JSONL、图表和任务完成标记。
- 张量引用统一为仓库相对路径。读取器兼容旧服务器绝对路径，模型和数据下载清单也使用相对路径。
- 16 个 V1 调度任务均已完成。调度器的 PID/GPU 实时状态与锁文件按服务器单独生成，完成标记随 Git 迁移。
- 迁移与复跑命令见 README，实验进度与证据边界见 `reports/v1_progress.md`。

### 2026-12-05 — V1 独立复核

- 在 `v1_diagnosis/audit/reproduce.py` 中加入 RoPE/KV 对照及 GRPO 贪心与随机配对复跑，保留原 Explorer 文件。
- SFT 原地 mask 与保坐标裁剪均恢复 4/4，连续编号裁剪为 2/4。GRPO 原贪心标签复现 80/80，随机读出在 80 题上出现 8 个配对改善和 7 个配对退化。
- RoPE 因果解释未通过，按用户指定的门槛停止 300+ 题扩展。详见 `VERIFICATION_REPORT.md`。

### 2026-12-05 — 冻结队列扩展

- 用户授权新一轮 300 题 Forced Exit 与 3A 坐标控制。先写入 `v1_diagnosis/verified/README.md` 和 `freeze.py`，冻结配额、题目级 seed、评分口径与比较组。
- `census.py` 对需要区分 Type-2 的题逐整数步读取轨迹，使用 SDPA forward 中捕获的投影查询和 KV 重算第 3 步 attention 熵。原始 KV 的前缀视图作为只读输入使用。
- `escape.py` 固定 3A 的 13 条来源、3 个配对 seed、干预位置和续推预算，独立设置物理缓存坐标与 RoPE。原始 Top-1 终止与降温促发的终止分别计数。
- `launch.sh` 为两模型和 Escape 分配互斥分片，启动前留出 CUDA 余量，重跑跳过已完成题目，完整结束后自动汇总。
- `summarize.py` 校验全部结果与冻结清单一致，并生成两类退化、全量/前瞻预警指标及题级配对 Escape 报告。原始 Probe 3 的混合 JSONL 仅选 3A 记录。
- 两模型 smoke 的 latent Top-1 与原引擎逐步一致，零步/最终显式 token 与已审计读出一致。14 项测试通过。SFT 300 题和 3A 312 条已完成，阶段报告只展示已完成模块。GRPO 完成后自动覆盖为完整报告。
- GRPO 可按未完成的冻结题号重新分片。重分片仅在 SFT 和 3A 完全结束时启用，保留原分片结果，通过独立输出与复算前已完成索引互斥。
- 完整核验 600 条 census 和 312 条 3A 结果。SFT 的 Type-1/Type-2 为 14/8，GRPO 为 3/9。固定 RoPE 和投影条件下，添加 mask 将自然结束从 2/39 提高至 13/39。最终报告见 `v1_diagnosis/verified/RESULTS.md`。

## Runbook

### Environment

```bash
conda activate "$PWD/.conda"
```

环境创建时显式安装官方匹配的 PyTorch/Transformers；`requirements.txt` 按技能约束不包含 PyTorch 及版本号。

### Download pinned assets

```bash
python scripts/download_assets.py --config configs/v0.yaml
```

下载两个固定 revision 的 1B checkpoint 与四个官方测试集；已存在且校验通过的文件会跳过。

### Smoke test

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/run_experiments.py --config configs/v0.yaml --stage smoke
```

运行 5 题最小链路，输出到 `results/`，覆盖生成、评分、轨迹捕获、KV 前缀重放和一次插值续推。

### Full V0 and analysis

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/run_experiments.py --config configs/v0.yaml --stage all --model latent_sft
CUDA_VISIBLE_DEVICES=6 python scripts/run_experiments.py --config configs/v0.yaml --stage all --model latent_grpo
python scripts/analyze_results.py --config configs/v0.yaml
```

按 E0→E1→E2→E3 顺序断点续跑；分析脚本只从已有真实结果生成 `figures/` 与 `reports/generated_summary.md`，不覆盖最终审计报告。

### V1 E0/E1

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/run_v1.py --config configs/v1.yaml --stage e0e1
```

严格重放已有 8 条 GRPO 截断轨迹，再从配对 prefix 执行 Cold Stop、联合停止、相对位置强制结束和离散推理 smoke test。

### V1 E2

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/run_v1.py --config configs/v1.yaml --stage e2-smoke --model latent_grpo --protocol official
CUDA_VISIBLE_DEVICES=7 python scripts/run_v1.py --config configs/v1.yaml --stage e2 --model latent_grpo --protocol official
```

正式运行可置于 tmux；输出逐条 fsync，重复命令会跳过已完成的 `(problem_id, path_index, seed)`。

```bash
tmux new-session -d -s latent_v1_e2 -c "$PWD" 'mkdir -p logs && bash scripts/run_v1_e2_tmux.sh 7 > logs/v1_e2_tmux.log 2>&1'
```

### V1 E3 shard

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/run_v1.py --config configs/v1.yaml --stage e3 --model latent_grpo --protocol official --shard-index 0 --num-shards 2
```

E3 要求对应 E2 文件已有 832 行；每个 shard 写入 `results/v1/layerwise/{model}__{protocol}__shard{index}.jsonl`，可安全并行。

### V1 GPU dispatcher

```bash
tmux new-session -d -s latent_v1_dispatcher -c "$PWD" 'mkdir -p logs && ./.conda/bin/python scripts/gpu_dispatcher.py --config configs/gpu_queue.yaml >> logs/v1_gpu_dispatcher.log 2>&1'
```

调度器每 15 秒热重载队列；只有连续两次无 CUDA compute PID、显存低于 1 GiB 且利用率低于 10% 的卡会被领取。状态写入 `results/v1/scheduler/state.json`。

E3 八个任务完成后，队列会自动开放 E4 的 8 个 GRPO shard；E4 输出位于 `results/v1/escape/`。

