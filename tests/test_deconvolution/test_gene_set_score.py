"""Tests for gene set scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spatialgpu.deconvolution.gene_set_score import gene_set_score


class TestGeneSetScore:
    @pytest.fixture
    def adata_simple(self):
        import anndata as ad

        np.random.seed(42)
        n_spots, n_genes = 30, 200
        X = np.random.poisson(5, (n_spots, n_genes)).astype(np.float64)
        gene_names = [f"GENE{i}" for i in range(n_genes)]
        adata = ad.AnnData(X=sparse.csr_matrix(X))
        adata.var_names = pd.Index(gene_names)
        adata.obs_names = pd.Index([f"spot_{i}" for i in range(n_spots)])
        return adata

    def test_custom_gene_sets(self, adata_simple):
        gene_sets = {
            "SetA": ["GENE0", "GENE1", "GENE2", "GENE3", "GENE4"],
            "SetB": ["GENE10", "GENE11", "GENE12"],
        }
        result = gene_set_score(adata_simple, gene_sets)
        assert "spacet" in result.uns
        assert "GeneSetScore" in result.uns["spacet"]
        scores = result.uns["spacet"]["GeneSetScore"]
        assert scores.shape == (2, 30)
        assert "SetA" in scores.index
        assert "SetB" in scores.index

    def test_scores_range(self, adata_simple):
        gene_sets = {
            "SetA": ["GENE0", "GENE1", "GENE2"],
        }
        result = gene_set_score(adata_simple, gene_sets)
        scores = result.uns["spacet"]["GeneSetScore"]
        # UCell scores should be in [0, 1]
        assert scores.values.min() >= 0
        assert scores.values.max() <= 1

    def test_empty_gene_set(self, adata_simple):
        gene_sets = {
            "Empty": ["NONEXISTENT_GENE1", "NONEXISTENT_GENE2"],
        }
        result = gene_set_score(adata_simple, gene_sets)
        scores = result.uns["spacet"]["GeneSetScore"]
        # All zeros for non-existent genes
        np.testing.assert_array_equal(scores.loc["Empty"].values, 0)

    def test_invalid_builtin_raises(self, adata_simple):
        with pytest.raises(ValueError, match="must be a dict"):
            gene_set_score(adata_simple, "InvalidName")

    def test_accumulation(self, adata_simple):
        gs1 = {"SetA": ["GENE0", "GENE1"]}
        gs2 = {"SetB": ["GENE10", "GENE11"]}
        result = gene_set_score(adata_simple, gs1)
        result = gene_set_score(result, gs2)
        scores = result.uns["spacet"]["GeneSetScore"]
        assert "SetA" in scores.index
        assert "SetB" in scores.index


def _adata_from(X, genes):
    import anndata as ad

    adata = ad.AnnData(X=np.asarray(X, dtype=np.float64))
    adata.var_names = pd.Index(genes)
    adata.obs_names = pd.Index([f"s{i}" for i in range(adata.n_obs)])
    return adata


class TestUCellFormula:
    """Scores follow UCell::ScoreSignatures_UCell (SpaCET.GeneSetScore)."""

    def test_hand_computed_with_max_rank(self):
        from spatialgpu.deconvolution.gene_set_score import _ucell_score

        # One spot, descending expression -> ranks 1..5; maxRank=3
        adata = _adata_from([[5, 4, 3, 2, 1]], ["g1", "g2", "g3", "g4", "g5"])
        sets = {
            "top": ["g1", "g2"],  # ranks 1,2 -> sum 3 = min -> 1
            "mid": ["g2", "g3"],  # ranks 2,3 -> 1 - (5-3)/(6-3) = 1/3
            "low": ["g4", "g5"],  # capped 3,3 -> 0
            "missing": ["g1", "absent"],  # 1 + imputed 3 -> 1 - 1/3 = 2/3
        }
        scores = _ucell_score(adata, sets, max_rank=3)["s0"]
        np.testing.assert_allclose(
            scores.loc[["top", "mid", "low", "missing"]].values,
            [1.0, 1 / 3, 0.0, 2 / 3],
        )

    def test_ties_use_average_rank(self):
        from spatialgpu.deconvolution.gene_set_score import _ucell_score

        # g1,g2 tie for ranks 1-2 -> 1.5 each; g3..g5 tie for 3-5 -> 4 each
        adata = _adata_from([[7, 7, 0, 0, 0]], ["g1", "g2", "g3", "g4", "g5"])
        scores = _ucell_score(adata, {"a": ["g1", "g3"]}, max_rank=5)["s0"]
        # sum = 1.5 + 4 = 5.5, min = 3, denom = 2*5 - 3 = 7
        np.testing.assert_allclose(scores["a"], 1 - 2.5 / 7)

    def test_genes_beyond_default_max_rank_score_zero(self):
        from spatialgpu.deconvolution.gene_set_score import _ucell_score

        n = 4000
        genes = [f"g{i}" for i in range(n)]
        adata = _adata_from([np.arange(n, 0, -1)], genes)  # g_i has rank i+1
        scores = _ucell_score(adata, {"deep": genes[2990:3000]})["s0"]
        assert scores["deep"] == 0.0

    def test_signature_longer_than_max_rank_raises(self):
        from spatialgpu.deconvolution.gene_set_score import _ucell_score

        adata = _adata_from([[3, 2, 1]], ["g1", "g2", "g3"])
        with pytest.raises(ValueError, match="maxRank"):
            _ucell_score(adata, {"big": ["g1", "g2", "g3"]}, max_rank=2)
