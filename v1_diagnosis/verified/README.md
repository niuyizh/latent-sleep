# V1 冻结队列上的诊断复核

## 冻结方案

- 300 道新题，两模型共享题目与单路径 seed。随机种子为 20261205。分层配额为 GSM8K-Hard 120、GSM8K-Aug 60、SVAMP 60、MultiArith 60。排除两个旧 split 的全部题目与归一化完全同文题，包含此前留出题。按来源配额均匀随机抽取，模型结果和答案值不参与选题。
- 每题在每个冻结 BF16 checkpoint 上走一条统一 Top-10 Gumbel 路径。停止与步数上限沿用 V1 引擎。Forced Exit 使用完整结束 marker、原 RoPE、48 token 贪心上限和上次独立复核的严格数值 boxed 规则。
- Type-1 为零步正确、最终错误。Type-2 为零步和最终错误，存在某个严格中间状态的正确读出。Type-2 对可能入组的题逐整数步检查，遇到首个正确即可结束搜索。两端正确性已经确定后可跳过对类型判定无贡献的中间读出。
- 固定 landmark 为输入恰好 3 个 latent embedding 后。预先固定预警方向为余弦升高、曲率减小、token 熵下降、attention 熵下降。以原始联合规则标记停滞，以 Type-1 或 Type-2 标记退化。分别报告停滞、退化及并集。报告全队列的在线策略表现、实际能发出特征的尚未退出轨迹的前瞻 AUC、覆盖率、阳性数及 PR 的 prevalence 基线。尚未退出且未在 landmark 前触发停滞的轨迹构成前瞻子集。全队列策略给短轨迹最低预警等级，已触发停滞者为最高等级。特征从同一 SDPA forward 的 Q/K 重算 softmax，不切换轨迹的注意力后端。
- 3A 在原来的 13 条 GRPO 开发集 stall 来源、同一干预位置和每条 3 个原 seed 上复跑。全部机制主比较统一 Top-10 Gumbel，显式指定每一步 RoPE，固定剩余预算。使用完整 KV 原输入、完整 KV 投影、mask 原输入、mask 投影，以及投影下的有无 mask 的 3 步 cooling 对照。物理裁剪的保坐标和连续编号对照只在无 cooling 的投影组比较。主要终点为预算用尽前自然预测结束标记，报告逐题配对 95% 区间。
- 每个 CUDA 进程的 allocator 上限是物理卡显存的 0.25。结果同时保留原始输出和逐题记录。

题目级统计使用分层 bootstrap。相同问题的多个 Escape seed 或协议结果保持成簇。最终报告由完整队列自动生成。

曲率记录为相邻 hidden 位移向量间的夹角（弧度），与 Explorer 使用的 `1 − cosine` 单调等价。attention 熵为当前 query 到所有可见 key 的 softmax 熵，平均所有层与 query head 后再除以可见长度的自然对数。token 熵在 Top-K 和 Gumbel 之前计算。采样估计对应上述固定数据集配比。

## 运行

从项目根目录用原有 `.conda` 环境运行。长队列使用 tmux。启动器针对 8 卡，启动时检查每卡的可用显存，配置需要与机器已获分配的 GPU 相符。

```bash
mkdir -p logs/verified-v1
tmux new-session -d -s latent_v1_verified -c "$PWD" \
  'bash v1_diagnosis/verified/launch.sh >> logs/verified-v1/launcher.log 2>&1'
wc -l v1_diagnosis/verified/outputs/*.jsonl
```

各分片按题落盘并校验去重。启动器在队列全部完成后生成 `RESULTS.md` 与 `summary.json`。各 GPU 的日志在 `logs/verified-v1/`。输入数据与权重按项目根目录的固定来源清单恢复。

本次 3A 与 SFT 完成后，保留了 GRPO 已落盘的 255 题，将 45 道剩余题重新分配给可用卡。若该队列需要恢复，结束本项目旧队列后用 `bash v1_diagnosis/verified/launch.sh --rebalance`。重分片使用原冻结题号和 seed。
