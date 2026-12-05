from pathlib import Path

from latent_sleep.data import build_split, extract_answer, has_boxed_answer, is_correct


def test_answer_extraction_and_numeric_equivalence() -> None:
    assert extract_answer("work... \\boxed{-1,234.5}") == "-1,234.5"
    assert extract_answer("answer #### 18") == "18"
    assert is_correct("18.0", "18")
    assert is_correct("-9867630", "-9867630.0")
    assert not is_correct("17", "18")


def test_boxed_format_is_independent_from_numeric_fallback() -> None:
    assert has_boxed_answer(r"The answer is \boxed{12}.")
    assert not has_boxed_answer("The answer is 12.")
    assert extract_answer("The answer is 12.") == "12"


def test_balanced_split_is_reproducible() -> None:
    paths = {
        "gsm8k_aug": Path("data/GSM8k-Aug-test.jsonl"),
        "gsm8k_hard": Path("data/GSM8k-Hard-test.jsonl"),
        "svamp": Path("data/Svamp-test.jsonl"),
        "multiarith": Path("data/Multiarith-test.jsonl"),
    }
    a = build_split(paths, 50, 20261204)
    b = build_split(paths, 50, 20261204)
    assert [x.problem_id for x in a] == [x.problem_id for x in b]
    counts = {name: sum(x.dataset == name for x in a) for name in paths}
    assert counts == {"gsm8k_aug": 13, "gsm8k_hard": 13, "svamp": 12, "multiarith": 12}

