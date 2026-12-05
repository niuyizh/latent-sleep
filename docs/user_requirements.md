# User Requirements

## Research Scope

- 研究目标：以真实实验探索 LLM 连续隐空间计算及可干预性，不预设 Sleep 机制成立。
- 模型：仅使用 `DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-Top10` 与 `DJCheng/LLaMA3.2-1B-Instruct-Latent-GRPO-Top10`；权重冻结；BF16/FP16；不量化。
- 数据：优先作者发布的 GSM8K-Aug、GSM8K-Hard、SVAMP、MultiArith；固定种子抽约 50 题；先跑 5 题 smoke test。
- 实验：E0 基础复现、E1 轨迹观测、E2 正确路径插值、E3 小规模错误恢复；E2 跑通后才能开始 E3。
- 禁止：不训练、不下载 7B 以上模型、不调用付费 API、不伪造实验数据、不提前实现复杂 Sleep 框架。
- 证据：负面和反常结果同等记录；二维 PCA 只作描述，不作机制证明；区分观察、相关性、干预证据与假设。
- 进程：实验卡住时，只优先终止本项目启动的进程，不影响机器上的其他任务。

## Runtime Decisions

- 环境：项目内 `.conda`，Python 3.11.13；PyTorch 2.6.0、Transformers 4.51.1。
- 设备：选择当前空闲显存较多的 RTX 4090；与既有任务共存，不抢占或终止既有任务。
- 运行策略：自动下载、自动运行 smoke 和资源允许的完整 V0；所有阶段支持断点续跑。
- Git：本地仓库，不配置远端、不推送；权重、数据、原始大张量与日志排除。
- README：项目根目录。

### Document Preferences

- 中文正文，代码符号与标题可使用英文。
- 最终报告路径固定为 `reports/exploratory_report.md`。
- 图表必须来自真实结果并标注样本数量；证据不足时直接标注，不补画误导趋势。

## V1 Incremental Scope — Stall Diagnosis and Recovery

- 复用 V0 模型、50 题结果、BF16 表征、RNG 与评分器；不重复 V0，不训练、不换大模型。
- 主线优先级：V1-E0 解剖已有 8 条 GRPO 截断轨迹 → V1-E1 Cold Stop/强制结束 → V1-E2 新增 40 道未见 GSM8K-Hard 与低难度对照；再由结果决定 E3/E4。
- 初始联合停滞条件固定为全词表 entropy `<0.2` 且 adjacent final-hidden cosine `>0.995` 连续 3 步；该阈值不在已有 8 条上反复优化。
- E1 每个关键状态至少 5 个配对 seed；强制结束、离散 token 推理和回溯的所有前向步骤均计入成本。
- E2 每题 16 路；除各模型官方协议外增加同一 Top-10 Gumbel 协议。统计以题为独立单位，新增 40 题中预留 10 题验证子集，不用于选择干预参数。
- E3 采用逐层 logit lens；只有中间层保留显著不同候选且后续干预可检验时，才实现简单 LED-inspired latent embedding。
- E4 必须同时报告逃逸、再停滞、正常结束、正确率、前向步数、GPU 时间和正确控制轨迹破坏，不以 entropy 上升代替恢复。
- 支线 SFT 插值复核只在主线完成后运行；每 alpha 20 个配对 seed，并报告逐 pair 端点稳定性。
- V1 最终报告更新到 `reports/exploratory_report.md`，V1 图写入 `figures/v1/`，逐条结果写入 `results/v1/`；保留 V0 证据不覆盖。

## V1 GPU utilization and background execution

- 长实验在持久后台会话运行，Codex 退出后继续执行。
- 为 8 张 GPU 维护可热重载的实验队列；检测到真正空闲的卡后自动领取下一个满足依赖的任务。
- 不终止或叠加到其他用户的进程。GPU 只有在重复检查均显示无 CUDA compute process、低显存和低利用率时才可领取。
- 调度器只管理和重试自己启动的任务；已有实验继续断点续跑，不重复启动。
- 后续 V1 阶段按依赖提前排队，使 CPU 分析/编码与 GPU 实验并行。

