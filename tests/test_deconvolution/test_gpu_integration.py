"""End-to-end GPU pipeline tests.

Runs core pipeline functions with GPU backend and compares
output against CPU backend to verify numerical equivalence.
"""

import numpy as np
import pytest

from tests._gpu import gpu_available, skipno_gpu  # noqa: F401


@skipno_gpu
class TestGPUDeconvolutionEquivalence:

    @pytest.mark.parametrize("solver", ["auto", "fast"])
    def test_solver_equivalence(self, solver, flashregpy):
        """FlashReg's GPU solve (cuda_native) matches its CPU solve (omp)."""
        import spatialgpu as sp
        from spatialgpu.deconvolution.core import _solve_constrained_batch

        rng = np.random.RandomState(42)
        n_genes, n_cell, n_spots = 100, 8, 50
        A = np.abs(rng.randn(n_genes, n_cell))
        B = np.abs(rng.randn(n_genes, n_spots))
        theta_sum = np.full(n_spots, 0.8)
        pp_min = np.full(n_spots, 0.5)
        pp_max = np.full(n_spots, 0.9)
        args = (A, B, n_cell, theta_sum, pp_min, pp_max)

        try:
            sp.set_backend("cpu")
            cpu_result = _solve_constrained_batch(*args, solver=solver)
            sp.set_backend("gpu")  # raises if the GPU was not detected
            gpu_result = _solve_constrained_batch(*args, solver=solver)
        finally:
            sp.set_backend("auto")
        np.testing.assert_allclose(gpu_result, cpu_result, rtol=0, atol=1e-8)

    def test_cormat_equivalence(self):
        """GPU cormat matches CPU."""
        import spatialgpu as sp
        from spatialgpu.deconvolution.core import cormat

        rng = np.random.RandomState(42)
        X = rng.randn(200, 100)
        Y = rng.randn(200, 1)

        sp.set_backend("cpu")
        cpu_result = cormat(X, Y, method="spearman")

        sp.set_backend("gpu")  # raises if the GPU was not detected
        gpu_result = cormat(X, Y, method="spearman")
        np.testing.assert_allclose(
            gpu_result["cor_r"].values, cpu_result["cor_r"].values, atol=1e-3
        )
        sp.set_backend("auto")

    def test_pairwise_spearmanr_equivalence(self):
        """GPU pairwise Spearman matches CPU."""
        import spatialgpu as sp
        from spatialgpu.deconvolution.interaction import _pairwise_spearmanr

        rng = np.random.RandomState(42)
        mat = rng.randn(10, 200)

        sp.set_backend("cpu")
        cpu_rho, cpu_pval = _pairwise_spearmanr(mat)

        sp.set_backend("gpu")  # raises if the GPU was not detected
        gpu_rho, gpu_pval = _pairwise_spearmanr(mat)
        np.testing.assert_allclose(gpu_rho, cpu_rho, atol=1e-5)
        np.testing.assert_allclose(gpu_pval, cpu_pval, atol=1e-4)
        sp.set_backend("auto")


@skipno_gpu
class TestGPUGeneSetScoreEquivalence:

    def test_ucell_equivalence(self):
        """GPU UCell scoring matches CPU."""
        import anndata as ad

        import spatialgpu as sp
        from spatialgpu.deconvolution.gene_set_score import _ucell_score

        rng = np.random.RandomState(42)
        X = rng.randint(0, 100, (200, 500)).astype(np.float32)
        adata = ad.AnnData(X)
        adata.var_names = [f"Gene{i}" for i in range(500)]
        adata.obs_names = [f"Spot{i}" for i in range(200)]

        gene_sets = {"TestSet": [f"Gene{i}" for i in range(10)]}

        sp.set_backend("cpu")
        cpu_scores = _ucell_score(adata, gene_sets)

        sp.set_backend("gpu")  # raises if the GPU was not detected
        gpu_scores = _ucell_score(adata, gene_sets)
        np.testing.assert_allclose(gpu_scores.values, cpu_scores.values, atol=1e-5)
        sp.set_backend("auto")


@skipno_gpu
class TestGPUCalWeightsEquivalence:
    @staticmethod
    def _adata(n_spots=12000):
        import anndata as ad
        import pandas as pd

        rng = np.random.RandomState(0)
        obs = pd.DataFrame(
            {
                "coordinate_x_um": rng.uniform(0, 10000, n_spots),
                "coordinate_y_um": rng.uniform(0, 10000, n_spots),
            },
            index=[f"s{i}" for i in range(n_spots)],
        )
        return ad.AnnData(X=np.zeros((n_spots, 1)), obs=obs)

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"diag_as_zero": False}, {"k": 6}],
        ids=["default", "keep_diag", "k6"],
    )
    def test_cal_weights_matches_cpu(self, kwargs):
        """GPU cal_weights (n_spots > 1000, several chunks) equals CPU."""
        import spatialgpu as sp
        from spatialgpu.deconvolution.spatial_correlation import cal_weights

        adata = self._adata()
        try:
            sp.set_backend("cpu")
            W_cpu = cal_weights(adata, **kwargs).tocsr()
            sp.set_backend("gpu")
            W_gpu = cal_weights(adata, **kwargs).tocsr()
        finally:
            sp.set_backend("auto")
        assert W_cpu.nnz > 0
        assert W_gpu.nnz == W_cpu.nnz
        assert abs(W_gpu - W_cpu).max() < 1e-8

    def test_cal_weights_matches_cpu_on_visium_grid(self):
        """H3: exact-grid ties at d == radius must be decided like the CPU."""
        import anndata as ad
        import pandas as pd

        import spatialgpu as sp
        from spatialgpu.deconvolution.spatial_correlation import cal_weights

        rows, cols = np.meshgrid(np.arange(40), np.arange(80), indexing="ij")
        keep = (rows % 2) == (cols % 2)
        obs = pd.DataFrame(
            {
                "coordinate_x_um": cols[keep] * 0.5 * 100.0,
                "coordinate_y_um": rows[keep] * 0.5 * np.sqrt(3) * 100.0,
            },
            index=[f"s{i}" for i in range(int(keep.sum()))],
        )
        adata = ad.AnnData(X=np.zeros((len(obs), 1)), obs=obs)
        try:
            sp.set_backend("cpu")
            W_cpu = cal_weights(adata).tocsr()
            sp.set_backend("gpu")
            W_gpu = cal_weights(adata).tocsr()
        finally:
            sp.set_backend("auto")
        assert W_gpu.nnz == W_cpu.nnz
        assert abs(W_gpu - W_cpu).max() < 1e-12
