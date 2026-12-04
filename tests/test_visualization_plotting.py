"""Tests for spatialgpu.visualization.plotting."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("anndata")


@pytest.fixture
def adata():
    import anndata as ad

    rng = np.random.default_rng(0)
    n = 40
    a = ad.AnnData(
        X=rng.poisson(3, (n, 3)).astype(float),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
    )
    a.obsm["spatial"] = rng.uniform(0, 100, (n, 2))
    return a


class TestSpatialHeatmap:
    def test_single_gene_default_columns(self, adata):
        """H12: one gene with the default n_cols=4 used to raise AttributeError."""
        import spatialgpu as sp

        fig = sp.viz.spatial_heatmap(adata, genes=["g0"])
        assert len(fig.axes) >= 4
        visible = [ax for ax in fig.axes if ax.axison]
        assert any(ax.get_title() == "g0" for ax in visible)
        plt.close(fig)

    def test_genes_over_two_rows(self, adata):
        import spatialgpu as sp

        fig = sp.viz.spatial_heatmap(adata, genes=["g0", "g1", "g2", "g0", "g1"])
        titles = [ax.get_title() for ax in fig.axes if ax.axison]
        assert titles.count("g0") == 2 and titles.count("g1") == 2
        plt.close(fig)
