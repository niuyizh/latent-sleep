from __future__ import annotations

import torch

from latent_sleep.v1 import (
    _layerwise_target_positions,
    first_consecutive_trigger,
    js_from_probs,
    periodicity_metrics,
)


def test_js_divergence_identity_and_symmetry() -> None:
    p = torch.tensor([0.1, 0.3, 0.6])
    q = torch.tensor([0.6, 0.3, 0.1])
    assert abs(js_from_probs(p, p)) < 1e-7
    assert abs(js_from_probs(p, q) - js_from_probs(q, p)) < 1e-7
    assert js_from_probs(p, q) > 0


def test_first_consecutive_trigger_uses_run_end_position() -> None:
    steps = [
        {"step": 0, "entropy": 0.1, "hidden_cosine": None},
        {"step": 1, "entropy": 0.1, "hidden_cosine": 0.999},
        {"step": 2, "entropy": 0.3, "hidden_cosine": 0.999},
        {"step": 3, "entropy": 0.1, "hidden_cosine": 0.999},
        {"step": 4, "entropy": 0.1, "hidden_cosine": 0.999},
        {"step": 5, "entropy": 0.1, "hidden_cosine": 0.999},
    ]
    assert first_consecutive_trigger(
        steps,
        entropy_key="entropy",
        entropy_threshold=0.2,
        consecutive_steps=3,
    ) == 5
    assert first_consecutive_trigger(
        steps,
        entropy_key="entropy",
        entropy_threshold=0.2,
        consecutive_steps=3,
        cosine_threshold=0.995,
    ) == 5


def test_periodicity_detects_two_cycle() -> None:
    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    rows = periodicity_metrics(vectors, [1, 2, 1, 2], max_lag=3)
    lag_two = next(row for row in rows if row["lag"] == 2)
    assert lag_two["cosine_mean"] == 1.0
    assert lag_two["top1_agreement"] == 1.0


def test_layerwise_positions_are_clipped_and_deduplicated() -> None:
    assert _layerwise_target_positions("stalled", 10, 2, [0.25, 0.5]) == [
        ("pre_stall_minus4", 0),
        ("stall_entry", 2),
        ("stall_plus4", 6),
        ("stall_plus16", 9),
    ]
    assert _layerwise_target_positions("normal_correct", 2, None, [0.25, 0.5, 0.75, 1.0]) == [
        ("progress_0.25", 0),
        ("progress_0.75", 1),
    ]
