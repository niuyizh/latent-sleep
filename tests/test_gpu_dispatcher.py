from __future__ import annotations

from scripts.gpu_dispatcher import GPUState, gpu_is_free


def test_gpu_is_free_requires_no_compute_process() -> None:
    idle = GPUState(0, "gpu-0", 15, 49140, 0, ())
    occupied = GPUState(0, "gpu-0", 15, 49140, 0, (1234,))
    assert gpu_is_free(idle, 1000, 10)
    assert not gpu_is_free(occupied, 1000, 10)


def test_gpu_is_free_honors_memory_and_utilization_thresholds() -> None:
    assert not gpu_is_free(GPUState(0, "gpu-0", 1000, 49140, 0, ()), 1000, 10)
    assert not gpu_is_free(GPUState(0, "gpu-0", 15, 49140, 10, ()), 1000, 10)
