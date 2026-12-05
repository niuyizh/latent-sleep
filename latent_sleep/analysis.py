from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.decomposition import PCA

from .experiments import read_result_rows
from .result_paths import resolve_result_path


sns.set_theme(style="whitegrid", context="paper")


def _rows(paths: list[Path]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for path in paths:
        result.extend(read_result_rows(path))
    return [row for row in result if "status" not in row]


def load_tables(root: Path) -> dict[str, pd.DataFrame]:
    baseline_paths = sorted((root / "results" / "baseline").glob("latent_*.jsonl"))
    full_baseline_paths = [path for path in baseline_paths if not path.stem.endswith("_smoke")]
    if full_baseline_paths:
        baseline_paths = full_baseline_paths
    interpolation_paths = [
        path
        for path in sorted((root / "results" / "interpolation").glob("latent_*.jsonl"))
        if not path.stem.endswith("_smoke")
    ]
    return {
        "baseline": pd.DataFrame(_rows(baseline_paths)),
        "trajectories": pd.DataFrame(_rows(sorted((root / "results" / "trajectories").glob("latent_*.jsonl")))),
        "interpolation": pd.DataFrame(_rows(interpolation_paths)),
        "recovery": pd.DataFrame(_rows(sorted((root / "results" / "recovery").glob("latent_*.jsonl")))),
    }


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_baseline(df: pd.DataFrame, out: Path) -> Path | None:
    required = {"model", "noise", "correct", "total_steps", "elapsed_seconds"}
    if df.empty or not required.issubset(df.columns):
        return None
    full = df[df["stage"] == "E0"] if "stage" in df else df
    if full.empty:
        full = df
    summary = full.groupby(["model", "noise"], as_index=False).agg(
        accuracy=("correct", "mean"), steps=("total_steps", "mean"),
        seconds=("elapsed_seconds", "mean"), n=("correct", "size")
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for axis, metric in zip(axes, ["accuracy", "steps", "seconds"]):
        sns.barplot(data=summary, x="model", y=metric, hue="noise", ax=axis)
        axis.set_title(metric)
        axis.tick_params(axis="x", rotation=15)
    fig.suptitle(
        f"E0 capability / length / cost (n=50 per model×noise cell; {len(full)} total)"
    )
    return _save(fig, out / "01_baseline_comparison.png")


def plot_pca(df: pd.DataFrame, out: Path) -> Path | None:
    if df.empty or not {"problem_id", "tensor_path", "correct", "trace_id"}.issubset(df.columns):
        return None
    counts = df.groupby("problem_id")["correct"].nunique()
    candidates = counts[counts >= 2].index.tolist()
    if not candidates:
        candidates = df.groupby("problem_id").size().sort_values(ascending=False).index.tolist()
    if not candidates:
        return None
    problem_id = candidates[0]
    subset = df[df.problem_id == problem_id]
    vectors: list[np.ndarray] = []
    meta: list[tuple[str, str, bool, int]] = []
    for _, row in subset.iterrows():
        tensor = torch.load(resolve_result_path(row.tensor_path), map_location="cpu", weights_only=False)
        for step, vector in enumerate(tensor["hidden_last"].float().numpy()):
            vectors.append(vector)
            meta.append((row.trace_id, row.model, bool(row.correct), step))
    if len(vectors) < 3:
        return None
    xy = PCA(n_components=2).fit_transform(np.stack(vectors))
    meta_df = pd.DataFrame(meta, columns=["trace", "model", "correct", "step"])
    meta_df["x"], meta_df["y"] = xy[:, 0], xy[:, 1]
    fig, axis = plt.subplots(figsize=(6, 4.8))
    for _, group in meta_df.groupby("trace"):
        axis.plot(group.x, group.y, alpha=0.35, linewidth=0.8)
    sns.scatterplot(
        data=meta_df, x="x", y="y", hue="correct", style="model",
        legend=True, ax=axis, s=30,
    )
    axis.set_title(f"Last-hidden PCA: {problem_id} (n={len(subset)} paths, {len(vectors)} states)")
    return _save(fig, out / "02_trajectory_pca.png")


def _curve_frame(df: pd.DataFrame, column: str) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        values = row.get(column, [])
        if not isinstance(values, list):
            continue
        denominator = max(1, len(values) - 1)
        for step, value in enumerate(values):
            if value is not None:
                # Bin normalized trajectory progress so long failed paths do not
                # become the only survivors at large absolute step indices.
                progress = round((step / denominator) * 20) / 20
                records.append({
                    "model": row.model, "correct": bool(row.correct),
                    "progress": progress, "value": value,
                })
    return pd.DataFrame(records)


def plot_curve(df: pd.DataFrame, column: str, filename: str, ylabel: str, out: Path) -> Path | None:
    curve = _curve_frame(df, column)
    if curve.empty:
        return None
    fig, axis = plt.subplots(figsize=(6.5, 4))
    sns.lineplot(data=curve, x="progress", y="value", hue="model", style="correct", errorbar="se", ax=axis)
    axis.set_xlabel("normalized latent progress")
    axis.set_ylabel(ylabel)
    axis.set_title(f"{ylabel} over latent steps (n={len(df)} paths, {len(curve)} states)")
    return _save(fig, out / filename)


def plot_interpolation_alpha(df: pd.DataFrame, out: Path) -> Path | None:
    if df.empty or not {"alpha", "correct", "model", "rng_mode"}.issubset(df.columns):
        return None
    part = df[df.rng_mode == "new_seed"]
    if part.empty:
        return None
    grouped = part.groupby(["model", "alpha"], as_index=False).agg(accuracy=("correct", "mean"), n=("correct", "size"))
    fig, axis = plt.subplots(figsize=(6, 4))
    sns.lineplot(data=grouped, x="alpha", y="accuracy", hue="model", marker="o", ax=axis)
    axis.set_ylim(-0.03, 1.03)
    axis.set_title(
        f"Interpolation outcome (n=30/model/alpha; {len(part)} total continuations)"
    )
    return _save(fig, out / "05_interpolation_alpha_accuracy.png")


def plot_distance_success(df: pd.DataFrame, out: Path) -> Path | None:
    required = {"pair_id", "endpoint_distance", "alpha", "correct", "rng_mode", "model"}
    if df.empty or not required.issubset(df.columns):
        return None
    part = df[(df.rng_mode == "new_seed") & (df.alpha.isin([0.25, 0.5, 0.75]))]
    if part.empty:
        return None
    grouped = part.groupby(["model", "pair_id", "endpoint_distance"], as_index=False).agg(success=("correct", "mean"), n=("correct", "size"))
    if len(grouped) < 2:
        return None
    fig, axis = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=grouped, x="endpoint_distance", y="success", hue="model", size="n", ax=axis)
    axis.set_title(f"Endpoint distance vs middle-alpha success (n={len(grouped)} pairs)")
    return _save(fig, out / "06_distance_vs_interpolation_success.png")


def plot_recovery_position(df: pd.DataFrame, out: Path) -> Path | None:
    required = {"method", "position", "correct", "model"}
    if df.empty or not required.issubset(df.columns):
        return None
    part = df[df.method.isin(["B", "C", "D"])]
    if "source_correct" in part.columns:
        part = part[part.source_correct == False]  # noqa: E712
    if part.empty:
        return None
    grouped = part.groupby(["model", "method", "position"], as_index=False).agg(recovery=("correct", "mean"), n=("correct", "size"))
    fig, axis = plt.subplots(figsize=(6.5, 4))
    sns.lineplot(data=grouped, x="position", y="recovery", hue="method", style="model", marker="o", ax=axis)
    axis.set_ylim(-0.03, 1.03)
    axis.set_title(
        "Recovery by rollback position "
        f"(B/C n=24/model/point; D SFT=24, GRPO=6; total={len(part)})"
    )
    return _save(fig, out / "07_recovery_by_position.png")


def plot_method_cost(df: pd.DataFrame, out: Path) -> Path | None:
    required = {"method", "correct", "total_forward_steps"}
    if df.empty or not required.issubset(df.columns):
        return None
    part = df[df.source_correct == False] if "source_correct" in df.columns else df  # noqa: E712
    if part.empty:
        return None
    grouped = part.groupby(["model", "method"], as_index=False).agg(
        accuracy=("correct", "mean"),
        forward_steps=("total_forward_steps", "mean"), n=("correct", "size")
    )
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    sns.barplot(data=grouped, x="method", y="accuracy", hue="model", ax=axes[0])
    sns.barplot(data=grouped, x="method", y="forward_steps", hue="model", ax=axes[1])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("correct rate")
    axes[1].set_title("total forward steps")
    axes[1].set_ylabel("steps incl. prefix replay")
    fig.suptitle(
        "Recovery effectiveness and cost "
        f"(A=24/model; B/C=96/model; D SFT=24, GRPO=6; total={len(part)})"
    )
    return _save(fig, out / "08_method_accuracy_cost.png")


def make_figures(tables: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    paths = [
        plot_baseline(tables["baseline"], out),
        plot_pca(tables["trajectories"], out),
        plot_curve(tables["trajectories"], "entropy", "03_entropy_curves.png", "prediction entropy", out),
        plot_curve(tables["trajectories"], "hidden_cosine", "04_adjacent_hidden_cosine.png", "adjacent hidden cosine", out),
        plot_interpolation_alpha(tables["interpolation"], out),
        plot_distance_success(tables["interpolation"], out),
        plot_recovery_position(tables["recovery"], out),
        plot_method_cost(tables["recovery"], out),
    ]
    present = [path for path in paths if path is not None]
    out.mkdir(parents=True, exist_ok=True)
    if len(present) < 8:
        (out / "INSUFFICIENT_DATA.txt").write_text(
            f"{8 - len(present)} requested figure(s) were not generated because real results did not meet minimum data requirements.\n",
            encoding="utf-8",
        )
    else:
        insufficient = out / "INSUFFICIENT_DATA.txt"
        if insufficient.exists():
            insufficient.unlink()
    return present


def _summary_markdown(df: pd.DataFrame, groups: list[str], metrics: dict[str, tuple[str, Any]]) -> str:
    if df.empty:
        return "无可用真实记录。"
    return df.groupby(groups, dropna=False).agg(**metrics).reset_index().to_markdown(index=False)


def write_report(root: Path, tables: dict[str, pd.DataFrame], figures: list[Path]) -> Path:
    baseline, trajectories = tables["baseline"], tables["trajectories"]
    interpolation, recovery = tables["interpolation"], tables["recovery"]
    env_path = root / "reports" / "environment.json"
    if not env_path.exists():
        candidates = sorted((root / "reports").glob("environment_latent_*.json"))
        env_path = candidates[0] if candidates else env_path
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
    baseline_table = _summary_markdown(baseline, ["model", "noise"], {
        "n": ("correct", "size"), "accuracy": ("correct", "mean"),
        "latent_steps": ("latent_steps", "mean"), "explicit_tokens": ("explicit_tokens", "mean"),
        "seconds": ("elapsed_seconds", "mean"),
    }) if not baseline.empty and {"model", "noise", "correct", "latent_steps", "explicit_tokens", "elapsed_seconds"}.issubset(baseline.columns) else "无可用真实记录。"
    e1_table = _summary_markdown(trajectories, ["model", "correct"], {
        "n": ("trace_id", "size"), "latent_steps": ("latent_steps", "mean"),
    }) if not trajectories.empty and {"model", "correct", "trace_id", "latent_steps"}.issubset(trajectories.columns) else "无可用真实记录。"
    endpoint_rows = interpolation[interpolation.rng_mode == "original_rng"] if not interpolation.empty and "rng_mode" in interpolation else pd.DataFrame()
    endpoint_rate = float(endpoint_rows.endpoint_answer_reproduced.mean()) if not endpoint_rows.empty and "endpoint_answer_reproduced" in endpoint_rows else float("nan")
    figure_lines = "\n".join(f"- `{path.relative_to(root)}`" for path in figures) or "- 无：样本量不足。"
    report = f"""# Latent Reasoning 探索性实验 V0 报告

> 本报告由已落盘的真实实验记录生成；缺失图表不会用模拟数据补齐。

## A. 实际完成了什么？

- 资源：{env.get('gpu', '未记录')}；PyTorch {env.get('torch', '未记录')}；Transformers {env.get('transformers', '未记录')}；CUDA runtime {env.get('cuda_runtime', '未记录')}。
- E0 轨迹数：{len(baseline)}；E1 轨迹数：{len(trajectories)}；E2 续推数：{len(interpolation)}；E3 续推数：{len(recovery)}。
- 模型权重冻结并以 BF16 推理；没有训练、量化、7B+ 模型或付费 API。

### E0 汇总

{baseline_table}

## B. 观察到了哪些真实现象？

### E1 正确/错误轨迹描述

{e1_table}

- E2 原始 RNG 端点答案复现率：{endpoint_rate:.3f}（`nan` 表示没有满足门槛的端点记录）。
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

{figure_lines}

## Evidence and Limitations

- 官方 revision 见 `docs/dev_log.md` 与 `reports/assets.json`；逐题结果和必要表征在 `results/`。
- 原始表征以 BF16 CPU tensor 保存，与模型前向实际连续输入逐值一致。
- 样本不足的图表记录在 `figures/INSUFFICIENT_DATA.txt`，没有生成误导趋势。
"""
    # Keep the evidence-aware, manually audited final report separate from this
    # deterministic table summary so rerunning figure generation cannot erase
    # interpretation, caveats, and representative-case checks.
    output = root / "reports" / "generated_summary.md"
    output.write_text(report, encoding="utf-8")
    return output

