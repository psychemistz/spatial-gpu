"""Tests for spatialgpu.benchmarks.runner."""

from __future__ import annotations

import numpy as np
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


class TestBenchmarkSuiteInput:
    """D-M12: benchmark_suite leaves the caller's data alone and seeds labels."""

    @staticmethod
    def _adata():
        import anndata as ad
        import pandas as pd

        rng = np.random.default_rng(0)
        a = ad.AnnData(
            X=np.zeros((80, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(80)])
        )
        a.obsm["spatial"] = rng.uniform(0, 100, (80, 2))
        return a

    @staticmethod
    def _run(monkeypatch, adata):
        import spatialgpu.benchmarks.runner as runner

        seen = []

        def fake_benchmark(func, data, *args, **kwargs):
            seen.append(np.asarray(data.obs["cluster"]).copy())
            return None

        monkeypatch.setattr(runner, "benchmark", fake_benchmark)
        runner.benchmark_suite(
            adata, operations=["nhood_enrichment"], n_runs=1, compare=False
        )
        return seen[0]

    def test_caller_adata_untouched(self, monkeypatch):
        adata = self._adata()
        self._run(monkeypatch, adata)
        assert "cluster" not in adata.obs
        assert len(adata.obsp) == 0 and len(adata.uns) == 0

    def test_generated_labels_reproducible(self, monkeypatch):
        first = self._run(monkeypatch, self._adata())
        np.random.seed(999)  # the global stream must not matter
        second = self._run(monkeypatch, self._adata())
        np.testing.assert_array_equal(first, second)
        assert len(set(first)) > 1
