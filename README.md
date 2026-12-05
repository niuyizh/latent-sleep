# Latent Reasoning 探索性实验 V0–V1

本项目冻结两个作者发布的 1B Latent-SFT/Latent-GRPO checkpoint，使用标准 Hugging Face Transformers 逐步执行连续隐空间推理，记录真实 hidden state、Top-10 加权 latent embedding、熵、KV cache 前缀和后续答案，并进行正确路径插值与错误恢复干预。第三方官方代码固定在 `third_party/`，不直接修改。

V0 已完成。V1 已完成停滞重放、Cold Stop、扩展采样、逐层诊断和第一批非 LED 逃逸干预。查看 [V1 迁移进度](reports/v1_progress.md)、[V0 报告](reports/exploratory_report.md)、[开发与运行记录](docs/dev_log.md)和[固定来源版本](reports/source_revisions.json)。

## 换服务器

在克隆后的仓库根目录执行。源环境为 Python 3.11.13、PyTorch 2.6.0 + CUDA 12.4、Transformers 4.51.1、BF16。

```bash
conda create -y -p "$PWD/.conda" python=3.11.13 pip
./.conda/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
./.conda/bin/python -m pip install -r requirements.txt transformers==4.51.1 pytest
./.conda/bin/python scripts/download_assets.py --config configs/v0.yaml
./.conda/bin/python -m pytest -q
```

Git 包含实验代码、配置、逐条结果、图表、报告与调度完成标记。模型和测试数据通过固定版本的下载脚本恢复。开发时参考的四个上游仓库 checkout 可按 [来源清单](reports/source_revisions.json)选装，标准 Transformers 实验无需安装这些上游推理栈。

如需重绘 V0 PCA、重放原 RNG、运行插值支线或直接复用旧张量，将迁移包及校验文件复制到新仓库根目录后解压。迁移包在旧仓库的 `.migration/` 中，包含 BF16 表征、KV prefix 和 RNG 状态，目录结构与仓库一致。

```bash
sha256sum -c latent-sleep-tensors-20261205.tar.zst.sha256
tar --use-compress-program=zstd -xf latent-sleep-tensors-20261205.tar.zst
```

应用相同的配置和索引即可断点续跑。不同 GPU 或软件栈产生的结果应先验证严格重放，再与原结果合并。当前 E2–E4 已生成的结果可直接读取，迁移后无需重跑。

## 调度与分析

有新任务时，将任务追加到 `configs/gpu_queue.yaml`，并按新服务器实际分配的物理 GPU 调整 `allowed_gpu_ids`。调度器按完成标记跳过旧任务，并热重载配置。

```bash
mkdir -p logs
tmux new-session -d -s latent_v1_dispatcher -c "$PWD" \
  './.conda/bin/python scripts/gpu_dispatcher.py --config configs/gpu_queue.yaml >> logs/v1_gpu_dispatcher.log 2>&1'
./.conda/bin/python scripts/analyze_results.py --config configs/v0.yaml
```

V0 分析入口会刷新八张图和 `reports/generated_summary.md`。V1 完整分析与后续项目见 [V1 迁移进度](reports/v1_progress.md)。

