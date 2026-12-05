from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Problem:
    problem_id: str
    dataset: str
    source_index: int
    problem: str
    gold: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if "problem" not in row or "answer" not in row:
                raise ValueError(f"Missing problem/answer at {path}:{line_number}")
            rows.append(row)
    return rows


def _balanced_counts(names: list[str], n_total: int) -> dict[str, int]:
    base, remainder = divmod(n_total, len(names))
    return {name: base + (idx < remainder) for idx, name in enumerate(names)}


def build_split(
    dataset_paths: dict[str, Path], n_total: int, seed: int
) -> list[Problem]:
    if n_total <= 0:
        raise ValueError("n_total must be positive")
    names = list(dataset_paths)
    counts = _balanced_counts(names, n_total)
    selected: list[Problem] = []
    for dataset_index, name in enumerate(names):
        rows = load_jsonl(dataset_paths[name])
        count = min(counts[name], len(rows))
        rng = random.Random(seed + dataset_index * 100_003)
        indices = sorted(rng.sample(range(len(rows)), count))
        for source_index in indices:
            row = rows[source_index]
            selected.append(
                Problem(
                    problem_id=f"{name}:{source_index}",
                    dataset=name,
                    source_index=source_index,
                    problem=str(row["problem"]),
                    gold=str(row["answer"]),
                )
            )
    random.Random(seed).shuffle(selected)
    return selected


def write_split(path: Path, problems: Iterable[Problem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for problem in problems:
            handle.write(json.dumps(problem.to_dict(), ensure_ascii=False) + "\n")


def _last_boxed(text: str) -> str | None:
    starts = list(re.finditer(r"\\boxed\s*\{", text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index]
    return None


_NUMBER_RE = re.compile(
    r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+(?:[eE][-+]?\d+)?"
)


def extract_answer(text: str) -> str:
    text = str(text)
    boxed = _last_boxed(text)
    if boxed is not None:
        return boxed.strip().strip("$ ")
    if "####" in text:
        tail = text.rsplit("####", 1)[-1].strip()
        match = _NUMBER_RE.search(tail)
        return match.group(0) if match else tail.splitlines()[0].strip()
    matches = _NUMBER_RE.findall(text)
    return matches[-1] if matches else ""


def has_boxed_answer(text: str) -> bool:
    """Return whether the requested output format contains a closed final box."""
    return _last_boxed(str(text)) is not None


def _numeric_value(value: str) -> Fraction | None:
    value = str(value).strip().strip("$ ")
    value = value.replace(",", "").replace("%", "")
    frac = re.fullmatch(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", value)
    if frac:
        try:
            return Fraction(frac.group(1)) / Fraction(frac.group(2))
        except (ValueError, ZeroDivisionError):
            return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return Fraction(str(number))


def normalize_answer(value: str) -> str:
    value = str(value).strip().strip("$ ")
    value = value.replace(",", "")
    if value.endswith("."):
        value = value[:-1]
    return re.sub(r"\s+", "", value)


def is_correct(prediction: str, gold: str, atol: float = 1e-5) -> bool:
    pred = normalize_answer(prediction)
    target = normalize_answer(gold)
    if pred == target:
        return True
    pred_value = _numeric_value(pred)
    gold_value = _numeric_value(target)
    if pred_value is None or gold_value is None:
        return False
    return abs(float(pred_value - gold_value)) <= atol

