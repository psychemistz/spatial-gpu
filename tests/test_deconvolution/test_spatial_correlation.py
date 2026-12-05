"""Tests for spatial correlation (Moran's I)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spatialgpu.deconvolution.spatial_correlation import (
    cal_weights,
    spatial_correlation,
)


class TestCalWeights:
    @pytest.fixture
    def adata_grid(self):
        """Create AnnData with grid spatial coordinates."""
        import anndata as ad

        n = 25  # 5x5 grid
        rows, cols = np.meshgrid(range(5), range(5))
        x_um = cols.ravel().astype(np.float64) * 100.0
        y_um = rows.ravel().astype(np.float64) * 100.0

        adata = ad.AnnData(
            X=np.random.poisson(5, (n, 50)).astype(np.float64),
            obs=pd.DataFrame(
                {"coordinate_x_um": x_um, "coordinate_y_um": y_um},
                index=[f"spot_{i}" for i in range(n)],
            ),
        )
        adata.var_names = pd.Index([f"gene_{i}" for i in range(50)])
        return adata

    def test_symmetric(self, adata_grid):
        W = cal_weights(adata_grid, radius=150, sigma=100)
        diff = W - W.T
        assert abs(diff).max() < 1e-10

    def test_zero_diagonal(self, adata_grid):
        W = cal_weights(adata_grid, radius=150, sigma=100)
        diag = W.diagonal()
        np.testing.assert_array_equal(diag, 0)

    def test_rbf_decay(self, adata_grid):
        """Closer spots should have higher weights."""
        W = cal_weights(adata_grid, radius=500, sigma=100)
        W_dense = W.toarray()
        # Spot 0 and spot 1 are distance 100 apart
        # Spot 0 and spot 5 are distance 100 apart
        # Spot 0 and spot 6 are distance ~141 apart
        w_close = W_dense[0, 1]  # distance 100
        w_far = W_dense[0, 6]  # distance ~141
        assert w_close > w_far

    def test_radius_cutoff(self, adata_grid):
        """No edges beyond radius."""
        W = cal_weights(adata_grid, radius=110, sigma=100)
        W_dense = W.toarray()
        # Corner spots (0,0) and (4,4) are far apart
        assert W_dense[0, 24] == 0

    def test_sparse_output(self, adata_grid):
        W = cal_weights(adata_grid, radius=150, sigma=100)
        assert sparse.issparse(W)

    def test_shape(self, adata_grid):
        W = cal_weights(adata_grid, radius=150, sigma=100)
        assert W.shape == (25, 25)


class TestSpatialCorrelation:
    @pytest.fixture
    def adata_spatial(self):
        """AnnData with spatially structured expression."""
        import anndata as ad

        np.random.seed(42)
        n = 100
        x_um = np.random.rand(n) * 1000.0
        y_um = np.random.rand(n) * 1000.0

        # Create spatially autocorrelated gene
        X = np.random.poisson(5, (n, 20)).astype(np.float64)
        # Gene 0: spatial gradient (correlated with x position)
        X[:, 0] = (x_um / 1000 * 20).astype(int)

        adata = ad.AnnData(
            X=X,
            obs=pd.DataFrame(
                {"coordinate_x_um": x_um, "coordinate_y_um": y_um},
                index=[f"s{i}" for i in range(n)],
            ),
        )
        adata.var_names = pd.Index([f"g{i}" for i in range(20)])
        return adata

    def test_univariate_output_format(self, adata_spatial):
        W = cal_weights(adata_spatial, radius=300, sigma=100)
        result = spatial_correlation(
            adata_spatial,
            mode="univariate",
            item=["g0", "g1"],
            W=W,
            n_permutation=100,
        )
        sc_res = result.uns["spacet"]["SpatialCorrelation"]["univariate"]
        assert isinstance(sc_res, pd.DataFrame)
        assert "p.Moran_I" in sc_res.columns
        assert "p.Moran_Z" in sc_res.columns
        assert "p.Moran_P" in sc_res.columns
        assert "p.Moran_Padj" in sc_res.columns

    def test_spatially_correlated_gene_detected(self, adata_spatial):
        """Spatially structured gene should have high Moran's I."""
        W = cal_weights(adata_spatial, radius=300, sigma=100)
        result = spatial_correlation(
            adata_spatial,
            mode="univariate",
            item=["g0"],
            W=W,
            n_permutation=100,
        )
        sc_res = result.uns["spacet"]["SpatialCorrelation"]["univariate"]
        # Gene with spatial gradient should have positive Moran's I
        assert sc_res.loc["g0", "p.Moran_I"] > 0

    def test_pairwise_output_format(self, adata_spatial):
        W = cal_weights(adata_spatial, radius=300, sigma=100)
        result = spatial_correlation(
            adata_spatial,
            mode="pairwise",
            W=W,
        )
        sc_res = result.uns["spacet"]["SpatialCorrelation"]["pairwise"]
        assert isinstance(sc_res, pd.DataFrame)
        # Should be square
        assert sc_res.shape[0] == sc_res.shape[1]

    def test_pairwise_diagonal(self, adata_spatial):
        """Diagonal of pairwise Moran's I should be positive (self-correlation)."""
        W = cal_weights(adata_spatial, radius=300, sigma=100)
        result = spatial_correlation(
            adata_spatial,
            mode="pairwise",
            W=W,
        )
        sc_res = result.uns["spacet"]["SpatialCorrelation"]["pairwise"]
        diag = np.diag(sc_res.values)
        # Most diagonal values should be positive (univariate Moran's I)
        assert np.mean(diag > 0) > 0.3

    def test_invalid_mode_raises(self, adata_spatial):
        with pytest.raises(ValueError, match="Invalid mode"):
            spatial_correlation(adata_spatial, mode="invalid")


class TestRbfTripletsOnVisiumGrid:
    """H3: on Visium's exact hex grid ~36% of neighbour pairs sit at d == radius."""

    @staticmethod
    def _visium_adata(n_rows=30, n_cols=60):
        import anndata as ad

        rows, cols = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
        keep = (rows % 2) == (cols % 2)
        rows, cols = rows[keep], cols[keep]
        # Coordinates exactly as io.create_spacet_object_10x builds them
        obs = pd.DataFrame(
            {
                "coordinate_x_um": cols * 0.5 * 100.0,
                "coordinate_y_um": rows * 0.5 * np.sqrt(3) * 100.0,
            },
            index=[f"{r}x{c}" for r, c in zip(rows, cols)],
        )
        return ad.AnnData(X=np.zeros((len(obs), 1)), obs=obs)

    def test_candidate_path_matches_cpu_exactly(self):
        from scipy import sparse

        from spatialgpu.deconvolution.spatial_correlation import (
            _rbf_triplets_gpu,
            cal_weights,
        )

        adata = self._visium_adata()
        W_cpu = cal_weights(adata, radius=200, sigma=100).tocsr()
        coords = adata.obs[["coordinate_x_um", "coordinate_y_um"]].to_numpy()
        r, c, v = _rbf_triplets_gpu(coords, len(coords), 200, 100, xp=np)
        W = sparse.csr_matrix((v, (r, c)), shape=W_cpu.shape)
        assert W.nnz == W_cpu.nnz
        assert abs(W - W_cpu).max() < 1e-12


class TestMoranValues:
    """M26: Moran's I equals the textbook formula, not just 'has columns'."""

    @staticmethod
    def _inputs(seed=0):
        from scipy import sparse

        rng = np.random.default_rng(seed)
        n = 25
        W = sparse.random(n, n, density=0.2, random_state=seed, format="csr")
        W = W + W.T  # symmetric, non-negative weights
        X = rng.normal(size=(4, n))
        X[0] += np.arange(n) * 0.3  # a gene with spatial trend
        return X, W

    @staticmethod
    def _textbook_moran(x, y, W):
        """I = N/W * sum_ij w_ij (x_i - mx)(y_j - my) / sqrt(Sxx Syy)."""
        n = len(x)
        Wd = W.toarray()
        dx, dy = x - x.mean(), y - y.mean()
        num = sum(Wd[i, j] * dx[i] * dy[j] for i in range(n) for j in range(n))
        return n / Wd.sum() * num / np.sqrt((dx**2).sum() * (dy**2).sum())

    def test_univariate_matches_formula(self):
        from spatialgpu.deconvolution.spatial_correlation import (
            _compute_permutation_moran,
            _zscore_rows,
        )

        X, W = self._inputs()
        z = X.copy()
        _zscore_rows(z)
        genes = np.array([f"g{i}" for i in range(4)])
        res = _compute_permutation_moran(
            z,
            W,
            W.sum(),
            "univariate",
            genes,
            None,
            {g: i for i, g in enumerate(genes)},
            20,
        )
        for i, g in enumerate(genes):
            assert res.loc[g, "p.Moran_I"] == pytest.approx(
                self._textbook_moran(X[i], X[i], W), rel=1e-10
            )

    def test_bivariate_matches_formula(self):
        from spatialgpu.deconvolution.spatial_correlation import (
            _compute_permutation_moran,
            _zscore_rows,
        )

        X, W = self._inputs(1)
        z = X.copy()
        _zscore_rows(z)
        genes = np.array([f"g{i}" for i in range(4)])
        item = pd.DataFrame({"L": ["g0", "g2"], "R": ["g1", "g3"]})
        res = _compute_permutation_moran(
            z,
            W,
            W.sum(),
            "bivariate",
            genes,
            item,
            {g: i for i, g in enumerate(genes)},
            20,
        )
        assert res.loc["g0_g1", "p.Moran_I"] == pytest.approx(
            self._textbook_moran(X[0], X[1], W), rel=1e-10
        )
        assert res.loc["g2_g3", "p.Moran_I"] == pytest.approx(
            self._textbook_moran(X[2], X[3], W), rel=1e-10
        )


def test_rbf_triplets_chunking_does_not_change_weights():
    """M8: blocks sized from a memory budget give the same weights."""
    from scipy import sparse

    from spatialgpu.deconvolution.spatial_correlation import _rbf_triplets_gpu

    rng = np.random.default_rng(0)
    coords = rng.uniform(0, 2000, (700, 2))
    n = len(coords)
    full = sparse.csr_matrix(
        (lambda r, c, v: (v, (r, c)))(*_rbf_triplets_gpu(coords, n, 200, 100, xp=np)),
        shape=(n, n),
    )
    tiny = sparse.csr_matrix(
        (lambda r, c, v: (v, (r, c)))(
            *_rbf_triplets_gpu(coords, n, 200, 100, xp=np, max_bytes=20 * n * 8 * 4)
        ),
        shape=(n, n),
    )
    assert full.nnz > 0
    assert (full != tiny).nnz == 0


class _NoDeepcopy:
    def __deepcopy__(self, memo):
        raise AssertionError("uns was copied")


def test_vst_normalize_copies_only_counts():
    """L4: the VST fallback used to deep-copy the whole AnnData (incl. uns)."""
    import anndata as ad
    import scanpy as sc

    from spatialgpu.deconvolution.spatial_correlation import _vst_normalize_python

    rng = np.random.default_rng(0)
    counts = rng.poisson(3, (30, 12)).astype(np.float32)
    adata = ad.AnnData(X=counts)
    ref = ad.AnnData(X=counts.copy())
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)
    expected = np.asarray(ref.X, dtype=np.float64).T
    expected[(expected > 0).sum(axis=1) < 5, :] = 0.0

    adata.uns["big"] = _NoDeepcopy()
    np.testing.assert_array_equal(_vst_normalize_python(adata), expected)
    np.testing.assert_array_equal(adata.X, counts)  # input untouched
