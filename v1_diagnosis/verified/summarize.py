"""Validate complete outputs and report question-level uncertainty."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from freeze import HERE, MANIFEST, ROOT, rows


OUTPUT = HERE / "outputs"
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 20261205
LANDMARK = 3
DIRECTIONS = {"cosine": 1, "curvature": -1, "token_entropy": -1, "attention_entropy": -1}
ESCAPE_ARMS = (
    "full_raw", "full_pc1", "mask_raw", "mask_pc1", "full_pc1_cool3",
    "mask_pc1_cool3", "crop_pc1_same_rope", "crop_pc1_reset_rope",
)
CONTRASTS = (
    ("mask_pc1", "full_raw"), ("mask_pc1", "full_pc1"), ("mask_pc1", "mask_raw"),
    ("mask_raw", "full_raw"), ("full_pc1", "full_raw"),
    ("mask_pc1_cool3", "full_pc1_cool3"), ("mask_pc1_cool3", "mask_pc1"),
    ("crop_pc1_same_rope", "mask_pc1"), ("crop_pc1_reset_rope", "crop_pc1_same_rope"),
)


def interval(values: np.ndarray) -> list[float] | None:
    observed = values[np.isfinite(values)]
    return np.percentile(observed, [2.5, 97.5]).tolist() if len(observed) >= 100 else None


def stratified_weights(strata: list[str]) -> np.ndarray:
    groups = np.array(strata)
    weights = np.zeros((BOOTSTRAPS + 1, len(groups)), dtype=np.int16)
    weights[0] = 1
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for group in sorted(set(strata)):
        idx = np.flatnonzero(groups == group)
        n = len(idx)
        weights[1:, idx] = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    return weights


def aucs(y: list[bool], score: list[float], weights: np.ndarray) -> dict:
    if len(set(y)) != 2:
        return {"roc_auc": None, "roc_ci": None, "pr_auc": None, "pr_ci": None, "bootstrap_valid": 0}
    # Aggregate tied scores before tracing either curve. PR-AUC is average
    # precision, with the precision at each threshold weighting its recall jump.
    scores = np.array(score)
    order = np.argsort(-scores, kind="stable")
    labels = np.array(y, dtype=bool)[order]
    sorted_scores = scores[order]
    cut = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(y) - 1]
    sorted_weights = weights[:, order]
    tp = np.cumsum(sorted_weights * labels, axis=1)[:, cut]
    fp = np.cumsum(sorted_weights * ~labels, axis=1)[:, cut]
    valid = (tp[:, -1] > 0) & (fp[:, -1] > 0)
    tp, fp = tp[valid], fp[valid]
    tpr = tp / tp[:, [-1]]
    fpr = fp / fp[:, [-1]]
    zeros = np.zeros((len(tp), 1))
    recall_jump = np.diff(np.column_stack((zeros, tpr)), axis=1)
    fpr_jump = np.diff(np.column_stack((zeros, fpr)), axis=1)
    prev_recall = np.column_stack((zeros, tpr[:, :-1]))
    area = np.sum(fpr_jump * (tpr + prev_recall) / 2, axis=1)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    average_precision = np.sum(recall_jump * precision, axis=1)
    return {
        "roc_auc": float(area[0]), "roc_ci": interval(area[1:]),
        "pr_auc": float(average_precision[0]), "pr_ci": interval(average_precision[1:]),
        "bootstrap_valid": int(valid.sum() - 1),
    }


def read_census(model: str, manifest: list[dict]) -> list[dict]:
    stacked = [row for file in sorted(OUTPUT.glob(f"census-{model}-*.jsonl")) for row in rows(file)]
    sample_keys = {(s["problem_id"], s["index"], s["seed"], s["gold"]) for s in manifest}
    keys = {(s["problem_id"], s["index"], s["seed"], s["gold"]) for s in stacked}
    if len(keys) != len(stacked) or keys != sample_keys or any(s["model"] != model for s in stacked):
        raise ValueError(f"Expected 300 unique complete {model} records; found {len(stacked)}")
    for row in stacked:
        t = row["latent_steps"]
        zero, final = (row[k]["strict_correct"] for k in ("t0", "final"))
        middle = row["middle"]
        first = next((x["step"] for x in middle if x["strict_correct"]), None)
        expected = "type1" if zero and not final else "type2" if first is not None else "none"
        assert row["degradation"] == expected and row["landmark"] == LANDMARK
        assert len(row["latent_top1_ids"]) == t
        expected_readouts = 0 if zero or final else (first if first is not None else max(0, t - 1))
        assert len(middle) == expected_readouts
        assert [x["step"] for x in middle] == list(range(1, len(middle) + 1))
        assert (row["features"] is not None) == (t >= LANDMARK)
        if row["features"] is not None:
            assert set(row["features"]) == set(DIRECTIONS)
            assert all(math.isfinite(v) for v in row["features"].values())
    return sorted(stacked, key=lambda r: r["index"])


def label(row: dict, endpoint: str) -> bool:
    stall = row["stall_trigger"] is not None
    degrade = row["degradation"] != "none"
    return {"stall": stall, "degradation": degrade, "union": stall or degrade}[endpoint]


def early_stall(row: dict) -> bool:
    return row["stall_trigger"] is not None and row["stall_trigger"] <= LANDMARK


def at_risk(row: dict) -> bool:
    return row["latent_steps"] > LANDMARK and not early_stall(row)


def warning(rows_in: list[dict]) -> dict:
    results = {}
    for population in ("full_policy", "at_risk"):
        group = rows_in if population == "full_policy" else [r for r in rows_in if at_risk(r)]
        weights = stratified_weights([r["dataset"] for r in group])
        results[population] = {}
        for endpoint in ("union", "stall", "degradation"):
            targets = [label(r, endpoint) for r in group]
            per_feature = {}
            for feature, sign in DIRECTIONS.items():
                scores = [
                    float("inf") if early_stall(r) else
                    float("-inf") if not at_risk(r) else
                    sign * r["features"][feature]
                    for r in group
                ]
                per_feature[feature] = aucs(targets, scores, weights)
            results[population][endpoint] = {
                "n": len(group), "positive": sum(targets), "features": per_feature,
            }
    return results


def compute_census(group: list[dict]) -> dict:
    wrong = sum(not r["final"]["strict_correct"] for r in group)
    by_type = Counter(r["degradation"] for r in group)
    return {
        "n": len(group), "wrong": wrong, "type1": by_type["type1"], "type2": by_type["type2"],
        "t0_correct": sum(r["t0"]["strict_correct"] for r in group),
        "t_final_correct": len(group) - wrong,
        "stall": sum(label(r, "stall") for r in group), "truncated": sum(r["latent_truncated"] for r in group),
        "forced_exit_calls": sum(1 + bool(r["latent_steps"]) + len(r["middle"]) for r in group),
        "reached_landmark": sum(r["features"] is not None for r in group),
        "at_risk": sum(at_risk(r) for r in group), "early_stall": sum(early_stall(r) for r in group),
        "by_dataset": {
            key: {
                "n": len(selected), "wrong": sum(not r["final"]["strict_correct"] for r in selected),
                "type1": sum(r["degradation"] == "type1" for r in selected),
                "type2": sum(r["degradation"] == "type2" for r in selected),
            }
            for key in sorted({r["dataset"] for r in group})
            for selected in [[r for r in group if r["dataset"] == key]]
        },
        "warning": warning(group),
    }


def read_escape() -> dict:
    stacked = [row for file in sorted(OUTPUT.glob("escape-*.jsonl")) for row in rows(file)]
    cells = {arm: {} for arm in ESCAPE_ARMS}
    for r in stacked:
        key = (r["protocol"], r["problem_id"], r["seed"])
        if key in cells[r["arm"]]:
            raise ValueError(f"Duplicate escape record: {key} {r['arm']}")
        cells[r["arm"]][key] = r
    keys = set(cells["full_raw"])
    assert len(keys) == 39 and all(keys == set(cell) for cell in cells.values())
    assert len({(protocol, problem) for protocol, problem, _ in keys}) == 13
    for key in keys:
        base = cells["full_raw"][key]
        for arm in ESCAPE_ARMS:
            r = cells[arm][key]
            assert r["budget"] == base["budget"]
            assert r["source_seed"] == base["source_seed"] and r["trigger"] == base["trigger"]
            assert r["rope_start"] == (r["cache_length"] if arm == "crop_pc1_reset_rope" else base["rope_start"])
            assert r["policy_end"] == (r["natural_end"] or r["cooling_induced_end"])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    contrasts = {}
    for arm, baseline in CONTRASTS:
        by_question: dict[str, list[int]] = defaultdict(list)
        paired = []
        for key in sorted(keys):
            shift = int(cells[arm][key]["natural_end"]) - int(cells[baseline][key]["natural_end"])
            paired.append(shift)
            by_question[key[1]].append(shift)
        question_effects = np.array([np.mean(d) for d in by_question.values()])
        boot = rng.choice(question_effects, size=(BOOTSTRAPS, len(question_effects))).mean(axis=1)
        improved = int((question_effects > 0).sum())
        worse = int((question_effects < 0).sum())
        contrasts[f"{arm} vs {baseline}"] = {
            "net_question_weighted": float(question_effects.mean()), "ci": interval(boot),
            "pair_gains": paired.count(1), "pair_losses": paired.count(-1),
            "question_gains": improved, "question_losses": worse,
            "sign_p": binomtest(improved, improved + worse, 0.5).pvalue if improved + worse else None,
        }
    return {
        "n_pairs": 39, "independent_questions": len({problem for _, problem, _ in keys}),
        "arms": {arm: {
            flag: sum(r[flag] for r in data.values())
            for flag in ("natural_end", "policy_end", "cooling_induced_end", "reentered_stall")
        } for arm, data in cells.items()},
        "contrasts": contrasts,
    }


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100*n/d:.2f}%)" if d else f"{n}/{d} (NA)"


def metric(point: float | None, ci: list[float] | None) -> str:
    if point is None:
        return "NA"
    suffix = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else " [CI NA]"
    return f"{point:.3f}{suffix}"


def render(data: dict) -> str:
    lines = [
        "# V1 冻结 300 题复核结果", "",
        "两模型各使用同一批 300 道独立新题、一条固定 latent 路径和严格数值 boxed 评分。"
        "数据配比、预警方向、分层 bootstrap 和坐标对照的定义见 [冻结方案](README.md)。",
        "",
    ]
    if data.get("pending"):
        lines += [
            "**运行中。** 只展示已完成的独立实验。未完成队列为 "
            + "、".join(f"{stage} {done}/{expected}" for stage, (done, expected) in data["pending"].items())
            + "。", "",
        ]
    lines += [
        "## 退化池", "",
        "| 模型 | 零步正确 | 最终正确 | Type-1 / 全量 | Type-1 / 错题 | Type-2 / 全量 | Type-2 / 错题 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, r in data["census"].items():
        n, w = r["n"], r["wrong"]
        cells = [pct(r[field], d) for field, d in (
            ("t0_correct", n), ("t_final_correct", n), ("type1", n),
            ("type1", w), ("type2", n), ("type2", w),
        )]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    lines += ["", "### 分数据集", "",
              "| 模型 | 数据 | 题目 | 最终错题 | Type-1 | Type-2 |", "|---|---|---:|---:|---:|---:|"]
    for model, r in data["census"].items():
        for dataset, group in r["by_dataset"].items():
            lines.append(f"| {model} | {dataset} | {group['n']} | {group['wrong']} | {group['type1']} | {group['type2']} |")
    lines += ["", "## t=3 预警", ""]
    for model, r in data["census"].items():
        lines.append(
            f"- {model} 的停滞为 {r['stall']}/300，latent 截断为 {r['truncated']}/300。"
            f"{r['reached_landmark']} 题获得 t=3 特征，{r['at_risk']} 题进入前瞻子集。"
        )
    lines += [
        "", "PR-AUC 使用 average precision。方括号为以题为单位分层 bootstrap 的 95% 区间。"
        "全队列指标含已结束与已触发规则形成的固定优先级。前瞻子集衡量内部特征在尚未退出或触发的路径上的判别力。",
        "", "| 模型 | 口径 | 目标 | 阳性 / n | 特征 | ROC-AUC | PR-AUC |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for model, r in data["census"].items():
        for population, targets in r["warning"].items():
            for target, summary in targets.items():
                for feature, m in summary["features"].items():
                    lines.append(
                        f"| {model} | {population} | {target} | {summary['positive']}/{summary['n']} | {feature} | "
                        f"{metric(m['roc_auc'], m['roc_ci'])} | {metric(m['pr_auc'], m['pr_ci'])} |"
                    )
    e = data["escape"]
    if e is None:
        return "\n".join(lines + ["", "3A 分片仍在运行。", ""])
    lines += [
        "", "## 3A 坐标控制", "",
        f"13 条来源轨迹、{e['independent_questions']} 道独立题、每组 {e['n_pairs']} 次配对续推。"
        "自然结束要求未屏蔽前的 Top-1 为结束 marker 首 token。"
        "降温诱发终止另列。只有标记为 reset 的物理裁剪组改变 RoPE。",
        "", "| 条件 | 自然结束 | 执行策略时结束 | 降温诱发 | 续推触发停滞 |", "|---|---:|---:|---:|---:|",
    ]
    for arm, flags in e["arms"].items():
        counts = " | ".join(f"{v}/{e['n_pairs']}" for v in flags.values())
        lines.append(f"| {arm} | {counts} |")
    lines += [
        "", "差值用题级等加权计算，所有共享题号的来源和 seed 共同重采样。以下区间与双侧符号检验均按题。"
        "检验为单个已列对照的描述性结果。", "",
        "| 配对对照 | 配对增益 / 损失 | 题级变化和 95% 区间（百分点） | p |",
        "|---|---:|---:|---:|",
    ]
    for name, r in e["contrasts"].items():
        ci = [100 * x for x in r["ci"]]
        p = f"{r['sign_p']:.3f}" if r["sign_p"] is not None else "NA"
        lines.append(
            f"| {name} | {r['pair_gains']} / {r['pair_losses']} | "
            f"{100*r['net_question_weighted']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {p} |"
        )
    controlled = e["contrasts"]["mask_pc1 vs full_pc1"]
    joint = e["contrasts"]["mask_pc1 vs full_raw"]
    lines += [
        "", f"主比较中，保持 RoPE 和投影时添加 mask 的题级变化为 "
        f"{100*controlled['net_question_weighted']:+.2f} 个百分点。"
        f"联合干预相对于完整 KV 原输入为 {100*joint['net_question_weighted']:+.2f} 个百分点。"
        f"前者的区间{'完全高于 0' if controlled['ci'][0] > 0 else '完全低于 0' if controlled['ci'][1] < 0 else '覆盖 0'}。"
        "配对量仅覆盖这批已停滞的开发集来源。",
        "", "自然终止指标衡量逃逸。该组复跑只采集 latent 终止和停滞，未测最终正确恢复。", "",
    ]
    return "\n".join(lines)


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--escape-only", action="store_true", help="Summarize the completed Escape cases to stdout")
    parser.add_argument("--allow-partial", action="store_true", help="Write progress using completed stages only")
    args = parser.parse_args()
    if args.escape_only:
        print(json.dumps(read_escape(), ensure_ascii=False, indent=2))
        return
    manifest = rows(MANIFEST)
    if len(manifest) != 300:
        raise ValueError("No complete frozen manifest")
    data = {"census": {}, "escape": None, "bootstrap_replicates": BOOTSTRAPS, "pending": {}}
    for model in ("sft", "grpo"):
        count = sum(len(rows(file)) for file in OUTPUT.glob(f"census-{model}-*.jsonl"))
        if args.allow_partial and count < 300:
            data["pending"][model] = (count, 300)
        else:
            data["census"][model] = compute_census(read_census(model, manifest))
    escape_count = sum(len(rows(file)) for file in OUTPUT.glob("escape-*.jsonl"))
    if args.allow_partial and escape_count < 312:
        data["pending"]["3A"] = (escape_count, 312)
    else:
        data["escape"] = read_escape()
    lock = ROOT / "logs/verified-v1/summary.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    summary = HERE / "summary.json"
    with lock.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if data["pending"] and summary.is_file():
            previous = json.loads(summary.read_text(encoding="utf-8"))
            if not previous["pending"]:
                print(HERE / "RESULTS.md")
                return
        write_atomic(summary, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        write_atomic(HERE / "RESULTS.md", render(data))
    print(HERE / "RESULTS.md")


if __name__ == "__main__":
    main()
