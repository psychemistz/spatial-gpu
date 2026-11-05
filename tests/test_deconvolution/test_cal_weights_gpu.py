"""GPU-vs-CPU agreement for cal_weights and gpu_cdist.

The ``numpy_cupy`` tests run the GPU code path on CPU through a numpy-backed
``cupy`` stand-in, so the logic is covered without a device. The ``skipno_gpu``
tests run the real CUDA path on a Visium-like tissue spanning several chunks.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import spatialgpu.core.backend as backend_mod
import spatialgpu.deconvolution.spatial_correlation as sc_mod
from spatialgpu.deconvolution.spatial_correlation import cal_weights


def gpu_available():
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


skipno_gpu = pytest.mark.skipif(not gpu_available(), reason="No GPU available")

PARAMS = [(None, True), (None, False), (6, True), (6, False), (3, True)]


def visium_adata(n_target: int):
    """Hexagonal Visium-like lattice: 100 um centre spacing, alternate rows offset."""
    import anndata as ad

    n_side = int(np.ceil(np.sqrt(n_target)))
    r, c = np.divmod(np.arange(n_side * n_side), n_side)
    x = c * 100.0 + (r % 2) * 50.0
    y = r * 100.0 * np.sqrt(3) / 2
    obs = pd.DataFrame(
        {"coordinate_x_um": x, "coordinate_y_um": y},
        index=[f"s{i}" for i in range(len(x))],
    )
    return ad.AnnData(X=np.zeros((len(x), 1)), obs=obs)


def cpu_weights(adata, **kw):
    import spatialgpu as sp

    sp.set_backend("cpu")
    try:
        return cal_weights(adata, **kw)
    finally:
        sp.set_backend("auto")


def assert_same(W_gpu, W_cpu):
    W_gpu, W_cpu = W_gpu.tocsr(), W_cpu.tocsr()
    W_gpu.sort_indices()
    W_cpu.sort_indices()
    np.testing.assert_array_equal(W_gpu.indptr, W_cpu.indptr)
    np.testing.assert_array_equal(W_gpu.indices, W_cpu.indices)
    np.testing.assert_array_equal(W_gpu.data, W_cpu.data)


@pytest.fixture
def numpy_cupy(monkeypatch):
    """Route the GPU branch through numpy, with small chunks."""
    shim = types.ModuleType("cupy")
    shim.__dict__.update({k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
    shim.asnumpy = np.asarray
    monkeypatch.setitem(sys.modules, "cupy", shim)
    fake = types.SimpleNamespace(is_gpu_active=True)
    monkeypatch.setattr(backend_mod, "get_backend", lambda: fake)
    monkeypatch.setattr(sc_mod, "_GPU_CHUNK", 500, raising=False)
    shim.backend = fake
    return shim


@pytest.mark.parametrize("k,diag_as_zero", PARAMS)
def test_gpu_branch_matches_cpu(numpy_cupy, k, diag_as_zero):
    adata = visium_adata(2100)  # > 1000 takes the GPU branch; 5 chunks of 500
    kw = {"radius": 200, "sigma": 100, "k": k, "diag_as_zero": diag_as_zero}
    numpy_cupy.backend.is_gpu_active = False
    W_cpu = cal_weights(adata, **kw)
    numpy_cupy.backend.is_gpu_active = True
    W_gpu = cal_weights(adata, **kw)
    assert_same(W_gpu, W_cpu)


def test_gpu_cdist_offsets_zero_true_diagonal(numpy_cupy):
    from spatialgpu.core.gpu_ops import gpu_cdist

    rng = np.random.default_rng(0)
    X = rng.random((40, 16)) * 1e3  # d > 8: expansion path with cancellation
    D = gpu_cdist(X[10:25], X, row_offset=10)
    idx = np.arange(15)
    assert np.all(D[idx, idx + 10] == 0.0)
    off = np.ones_like(D, dtype=bool)
    off[idx, idx + 10] = False
    assert D[off].min() > 1.0


def test_gpu_cdist_identical_rows_exact_zero(numpy_cupy):
    from spatialgpu.core.gpu_ops import gpu_cdist

    rng = np.random.default_rng(42)
    A = rng.random((20, 2))
    assert np.all(np.diag(gpu_cdist(A, A.copy())) == 0.0)


@skipno_gpu
def test_gpu_cdist_chunk_diagonal_on_device():
    import cupy as cp

    from spatialgpu.core.gpu_ops import gpu_cdist

    rng = np.random.default_rng(1)
    for d in (2, 16):
        X = cp.asarray(rng.random((12000, d)) * 5000.0)
        D = gpu_cdist(X[5000:10000], X, row_offset=5000)
        i = cp.arange(5000)
        assert float(cp.abs(D[i, i + 5000]).max()) == 0.0


@skipno_gpu
@pytest.mark.parametrize("k,diag_as_zero", PARAMS)
def test_gpu_matches_cpu_visium_20k(k, diag_as_zero):
    """Realistic tissue: ~20k spots, four 5000-row chunks, radius boundary ties."""
    import spatialgpu as sp

    adata = visium_adata(20000)
    W_cpu = cpu_weights(adata, radius=200, sigma=100, k=k, diag_as_zero=diag_as_zero)
    sp.set_backend("auto")
    assert sp.get_backend().is_gpu_active
    W_gpu = cal_weights(adata, radius=200, sigma=100, k=k, diag_as_zero=diag_as_zero)
    assert sparse.issparse(W_gpu)
    assert_same(W_gpu, W_cpu)
