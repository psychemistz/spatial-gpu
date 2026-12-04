"""Tests for cell-cell interaction analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spatialgpu.deconvolution.interaction import (
    _bipartite_edge_swap,
    _cohens_d,
    identify_interface,
)


class TestBipartiteEdgeSwap:
    def test_preserves_degree(self):
        """Edge swap should preserve row and column degrees."""
        rng = np.random.RandomState(42)
        mat = np.zeros((10, 15), dtype=np.int32)
        # Create ~30 random edges
        for _ in range(30):
            i, j = rng.randint(0, 10), rng.randint(0, 15)
            mat[i, j] = 1

        row_deg_before = mat.sum(axis=1)
        col_deg_before = mat.sum(axis=0)

        result = _bipartite_edge_swap(mat.copy(), rng)

        row_deg_after = result.sum(axis=1)
        col_deg_after = result.sum(axis=0)

        np.testing.assert_array_equal(row_deg_before, row_deg_after)
        np.testing.assert_array_equal(col_deg_before, col_deg_after)

    def test_preserves_edge_count(self):
        """Total number of edges should be preserved."""
        rng = np.random.RandomState(42)
        mat = np.zeros((8, 12), dtype=np.int32)
        edges = [(0, 1), (0, 3), (2, 5), (3, 7), (5, 2), (7, 9)]
        for i, j in edges:
            mat[i, j] = 1

        result = _bipartite_edge_swap(mat.copy(), rng)
        assert result.sum() == mat.sum()

    def test_single_edge_unchanged(self):
        """With only one edge, no swap is possible."""
        rng = np.random.RandomState(42)
        mat = np.zeros((5, 5), dtype=np.int32)
        mat[2, 3] = 1

        result = _bipartite_edge_swap(mat.copy(), rng)
        np.testing.assert_array_equal(result, mat)


class TestCohensD:
    def test_identical_groups(self):
        x = np.ones(10)
        d = _cohens_d(x, x)
        assert d == 0.0

    def test_known_effect(self):
        g1 = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
        g2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        d = _cohens_d(g1, g2)
        # Large positive d (g1 > g2)
        assert d > 1.0

    def test_negative_effect(self):
        g1 = np.array([1.0, 2.0, 3.0])
        g2 = np.array([10.0, 11.0, 12.0])
        d = _cohens_d(g1, g2)
        assert d < 0


class TestIdentifyInterface:
    @pytest.fixture
    def mock_adata(self):
        """Create mock AnnData with deconvolution results for interface testing."""
        import anndata as ad

        spots = [
            "10x10",
            "10x12",
            "10x14",
            "11x11",
            "11x13",
            "12x10",
            "12x12",
            "12x14",
        ]
        n_spots = len(spots)

        # Malignant fractions: some spots are tumor, some are stroma
        mal_fracs = [0.8, 0.1, 0.7, 0.9, 0.05, 0.6, 0.02, 0.85]

        prop_mat = pd.DataFrame(
            {spot: [mf, 1 - mf] for spot, mf in zip(spots, mal_fracs)},
            index=["Malignant", "NonMalignant"],
        )

        adata = ad.AnnData(
            X=np.zeros((n_spots, 5)),
            obs=pd.DataFrame(index=pd.Index(spots)),
        )
        adata.uns["spacet"] = {
            "deconvolution": {"propMat": prop_mat},
        }
        return adata

    def test_classifies_tumor_stroma(self, mock_adata):
        result = identify_interface(mock_adata, malignant_cutoff=0.5)
        cci = result.uns["spacet"]["CCI"]
        interface = cci["interface"]
        assert "Interface" in interface.index

        # Spots with mal >= 0.5 should be Tumor
        assert interface.loc["Interface", "10x10"] == "Tumor"
        assert interface.loc["Interface", "11x13"] != "Tumor"

    def test_interface_spots_detected(self, mock_adata):
        result = identify_interface(mock_adata, malignant_cutoff=0.5)
        interface = result.uns["spacet"]["CCI"]["interface"]
        values = interface.loc["Interface"].values
        # Should have mix of Tumor, Stroma, and possibly Interface
        unique_vals = set(values)
        assert "Tumor" in unique_vals

    def test_invalid_cutoff_raises(self, mock_adata):
        with pytest.raises(ValueError, match="between 0 and 1"):
            identify_interface(mock_adata, malignant_cutoff=1.5)

    def test_missing_malignant_raises(self, mock_adata):
        with pytest.raises(ValueError, match="not found"):
            identify_interface(mock_adata, malignant="NonExistent")


class TestCellTypePairAlignment:
    def test_network_score_aligned_when_propmat_lacks_spots(self):
        import anndata as ad

        from spatialgpu.deconvolution.interaction import cci_cell_type_pair

        n = 200
        rng = np.random.default_rng(0)
        spots = [f"s{i}" for i in range(n)]
        adata = ad.AnnData(
            X=np.zeros((n, 1)),
            obs=pd.DataFrame(index=spots),
            var=pd.DataFrame(index=["g"]),
        )
        base = rng.uniform(0, 0.4, n)
        a = base + rng.uniform(0, 0.05, n)
        b = base + rng.uniform(0, 0.05, n)
        frac = np.vstack([a, b, 1 - a - b])
        prop_mat = pd.DataFrame(frac, index=["A", "B", "C"], columns=spots)
        prop_mat = prop_mat.iloc[:, 1:]  # deconvolution dropped one spot
        score = pd.Series(rng.normal(1, 0.3, n), index=spots)
        lr = np.vstack([score.values, score.values, np.full(n, 0.5)])
        coloc = pd.DataFrame(
            {
                "cell_type_1": ["A"],
                "cell_type_2": ["B"],
                "fraction_rho": [0.3],
                "fraction_pv": [0.01],
            }
        )
        adata.uns["spacet"] = {
            "deconvolution": {"propMat": prop_mat},
            "CCI": {
                "LRNetworkScore": lr,
                "LRNetworkScore_columns": spots,
                "LRNetworkScore_index": [
                    "Raw_expr",
                    "Network_Score",
                    "Network_Score_pv",
                ],
                "colocalization": coloc,
            },
        }

        cci_cell_type_pair(adata, ["A", "B"])

        cci = adata.uns["spacet"]["CCI"]
        groups = cci["interaction"]["groupMat"].loc["A_B"]
        both = score[groups[groups == "Both"].index].values
        single = score[groups[groups.isin(["A", "B"])].index].values
        expected = float(f"{_cohens_d(both, single):.2g}")
        got = cci["interaction"]["testRes"].loc["A_B", "groupCompare_cohen.d"]
        assert got == expected


class TestBatchedEdgeSwap:
    """bipartite_edge_swap_batch runs all permutations at once (NumPy/CuPy)."""

    @staticmethod
    def _random_network(seed=0, n_l=20, n_r=25, n_edges=80):
        rng = np.random.RandomState(seed)
        mat = np.zeros((n_l, n_r), dtype=np.int32)
        while mat.sum() < n_edges:
            mat[rng.randint(n_l), rng.randint(n_r)] = 1
        return mat

    @staticmethod
    def _to_mats(edges_l, perm_r, shape):
        mats = np.zeros((perm_r.shape[0], *shape), dtype=np.int32)
        for p in range(perm_r.shape[0]):
            np.add.at(mats[p], (edges_l, perm_r[p]), 1)
        return mats

    def test_preserves_degrees_without_duplicate_edges(self):
        from spatialgpu.core.gpu_ops import bipartite_edge_swap_batch

        mat = self._random_network()
        edges_l, perm_r = bipartite_edge_swap_batch(mat, n_perm=40, seed=1, xp=np)
        assert perm_r.shape == (40, mat.sum())
        mats = self._to_mats(edges_l, perm_r, mat.shape)
        assert mats.max() == 1  # no duplicate edges
        np.testing.assert_array_equal(mats.sum(axis=2), np.tile(mat.sum(1), (40, 1)))
        np.testing.assert_array_equal(mats.sum(axis=1), np.tile(mat.sum(0), (40, 1)))

    def test_rewires_like_sequential_swap(self):
        from spatialgpu.core.gpu_ops import bipartite_edge_swap_batch

        mat = self._random_network()
        n_perm = 200
        edges_l, perm_r = bipartite_edge_swap_batch(mat, n_perm=n_perm, seed=2, xp=np)
        batch = self._to_mats(edges_l, perm_r, mat.shape)
        rng = np.random.RandomState(3)
        seq = np.array([_bipartite_edge_swap(mat.copy(), rng) for _ in range(n_perm)])

        def kept(mats):  # fraction of original edges still present
            return (mats * mat).sum(axis=(1, 2)) / mat.sum()

        assert kept(batch).mean() < 0.6  # actually rewired
        assert abs(kept(batch).mean() - kept(seq).mean()) < 0.05
        # Per-cell edge frequencies agree between the two samplers
        r = np.corrcoef(batch.mean(0).ravel(), seq.mean(0).ravel())[0, 1]
        assert r > 0.9

    def test_reproducible_with_seed(self):
        from spatialgpu.core.gpu_ops import bipartite_edge_swap_batch

        mat = self._random_network()
        a = bipartite_edge_swap_batch(mat, n_perm=5, seed=7, xp=np)[1]
        b = bipartite_edge_swap_batch(mat, n_perm=5, seed=7, xp=np)[1]
        np.testing.assert_array_equal(a, b)

    def test_single_edge_unchanged(self):
        from spatialgpu.core.gpu_ops import bipartite_edge_swap_batch

        mat = np.zeros((5, 5), dtype=np.int32)
        mat[2, 3] = 1
        edges_l, perm_r = bipartite_edge_swap_batch(mat, n_perm=3, seed=0, xp=np)
        np.testing.assert_array_equal(edges_l, [2])
        np.testing.assert_array_equal(perm_r, [[3], [3], [3]])
