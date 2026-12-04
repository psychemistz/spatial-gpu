"""Tests for spatialgpu.benchmarks.runner."""

from __future__ import annotations

import pytest


class _FakeBackend:
    """Backend stand-in that reports a GPU, so the GPU leg runs without one."""

    def __init__(self, active: bool):
        self.is_gpu_available = True
        self.is_gpu_active = active

    def set(self, name: str) -> None:
        self.is_gpu_active = name in ("gpu", "cuda")


@pytest.fixture
def fake_backend(monkeypatch):
    import spatialgpu.benchmarks.runner as runner
    import spatialgpu.core.backend as backend_mod

    fake = _FakeBackend(active=False)
    monkeypatch.setattr(backend_mod, "get_backend", lambda: fake)
    monkeypatch.setattr(backend_mod, "set_backend", fake.set)

    def fake_benchmark(func, *args, n_runs=1, warmup=0, name=None, **kwargs):
        func(*args, **kwargs)
        return runner.BenchmarkResult(
            name=name,
            backend="gpu" if fake.is_gpu_active else "cpu",
            times=[1.0],
            mean_time=1.0,
            std_time=0.0,
            min_time=1.0,
            max_time=1.0,
        )

    monkeypatch.setattr(runner, "benchmark", fake_benchmark)
    return fake


@pytest.mark.parametrize("start_on_gpu", [False, True])
def test_compare_backends_restores_backend(fake_backend, start_on_gpu):
    """M22: the caller's backend is restored after comparing backends."""
    from spatialgpu.benchmarks.runner import compare_backends

    fake_backend.is_gpu_active = start_on_gpu
    res = compare_backends(lambda: None, n_runs=1, warmup=0, name="noop")
    assert "gpu" in res  # the GPU leg ran
    assert fake_backend.is_gpu_active is start_on_gpu


def test_compare_backends_restores_backend_on_error(fake_backend):
    from spatialgpu.benchmarks.runner import compare_backends

    def boom():
        if fake_backend.is_gpu_active:
            raise RuntimeError("boom")

    fake_backend.is_gpu_active = False
    with pytest.raises(RuntimeError, match="boom"):
        compare_backends(boom, n_runs=1, warmup=0, name="boom")
    assert fake_backend.is_gpu_active is False
