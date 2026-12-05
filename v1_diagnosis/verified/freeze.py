"""Freeze the shared question manifest before either model is run."""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "questions.jsonl"
SEED = 20261205
STRATA = {
    "gsm8k_hard": ("GSM8k-Hard-test.jsonl", 120),
    "gsm8k_aug": ("GSM8k-Aug-test.jsonl", 60),
    "svamp": ("Svamp-test.jsonl", 60),
    "multiarith": ("Multiarith-test.jsonl", 60),
}


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def freeze() -> list[dict]:
    previous = rows(ROOT / "results/split.jsonl") + rows(ROOT / "results/v1/expanded/split.jsonl")
    assert len(previous) == 102 and sum(r.get("split_role") == "heldout" for r in previous) == 10
    excluded_ids = {row["problem_id"] for row in previous}
    excluded_texts = {normalize_question(row["problem"]) for row in previous}
    rng = random.Random(SEED)
    selected = []
    for dataset, (filename, count) in STRATA.items():
        path = ROOT / "data" / filename
        candidates = list(enumerate(rows(path)))
        rng.shuffle(candidates)
        picked = 0
        for index, row in candidates:
            problem_id = f"{dataset}:{index}"
            text = normalize_question(row["problem"])
            if problem_id in excluded_ids or text in excluded_texts:
                continue
            selected.append({
                "problem_id": problem_id, "dataset": dataset, "source_index": index,
                "problem": row["problem"], "gold": str(row["answer"]),
            })
            excluded_texts.add(text)
            picked += 1
            if picked == count:
                break
        if picked != count:
            raise ValueError(f"{dataset} has only {picked}/{count} usable new questions")
    rng.shuffle(selected)
    for index, row in enumerate(selected):
        row["index"] = index
        row["seed"] = 54261205 + index
    return selected


def main() -> None:
    selected = freeze()
    if MANIFEST.exists():
        if rows(MANIFEST) != selected:
            raise ValueError(f"Existing frozen manifest differs from the protocol: {MANIFEST}")
    else:
        with MANIFEST.open("x", encoding="utf-8") as stream:
            for row in selected:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"frozen n={len(selected)} strata={dict(Counter(r['dataset'] for r in selected))}")


if __name__ == "__main__":
    main()
