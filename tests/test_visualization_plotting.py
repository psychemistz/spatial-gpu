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


class TestCategoricalColours:
    """M20: NaN labels, string palettes and >20 categories."""

    @staticmethod
    def _cat_adata(labels):
        import anndata as ad

        n = len(labels)
        a = ad.AnnData(
            X=np.zeros((n, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)])
        )
        a.obs["grp"] = pd.Categorical(labels)
        a.obsm["spatial"] = np.c_[np.arange(n, dtype=float), np.zeros(n)]
        return a

    @staticmethod
    def _facecolors(ax):
        return ax.collections[0].get_facecolors()[:, :3]

    def test_nan_label_not_coloured_as_last_category(self):
        import spatialgpu as sp

        a = self._cat_adata(["A", "B", None, "B"])
        fig, ax = plt.subplots()
        sp.viz.spatial_scatter(a, color="grp", ax=ax, show_legend=False)
        fc = self._facecolors(ax)
        assert not np.allclose(fc[2], fc[1])  # NaN != last category "B"
        plt.close(fig)

    def test_string_palette_is_a_colormap(self):
        import spatialgpu as sp

        a = self._cat_adata(["A", "B", "C"])
        fig, ax = plt.subplots()
        sp.viz.spatial_scatter(a, color="grp", ax=ax, palette="Set1", show_legend=False)
        set1 = np.asarray(plt.get_cmap("Set1").colors)[:3]
        np.testing.assert_allclose(self._facecolors(ax), set1, atol=1e-6)
        plt.close(fig)

    def test_more_than_20_categories_distinct(self):
        import spatialgpu as sp

        a = self._cat_adata([f"k{i:02d}" for i in range(25)])
        fig, ax = plt.subplots()
        sp.viz.spatial_scatter(a, color="grp", ax=ax, show_legend=False)
        fc = np.round(self._facecolors(ax), 6)
        assert len({tuple(c) for c in fc}) == 25
        plt.close(fig)

    def test_legend_does_not_draw_on_other_axes(self):
        import spatialgpu as sp

        a = self._cat_adata(["A", "B"])
        fig, (ax_other, ax) = plt.subplots(1, 2)
        plt.sca(ax_other)  # current axes is a different subplot
        sp.viz.spatial_scatter(a, color="grp", ax=ax, show_legend=True)
        assert len(ax_other.collections) == 0
        assert ax.get_legend() is not None
        plt.close(fig)


class TestSaveTargetsOwnFigure:
    """M19: save= writes the figure that holds `ax`, not the current figure."""

    @staticmethod
    def _record_saves(monkeypatch):
        from matplotlib.figure import Figure

        saved = []
        monkeypatch.setattr(Figure, "savefig", lambda self, *a, **k: saved.append(self))
        return saved

    def test_spatial_scatter(self, adata, monkeypatch, tmp_path):
        import spatialgpu as sp

        saved = self._record_saves(monkeypatch)
        fig1, ax1 = plt.subplots()
        fig2 = plt.figure()  # becomes the current figure
        sp.viz.spatial_scatter(adata, color="g0", ax=ax1, save=str(tmp_path / "a.png"))
        assert saved == [fig1]
        plt.close(fig1)
        plt.close(fig2)

    def test_show_masks(self, monkeypatch, tmp_path):
        import spatialgpu as sp

        saved = self._record_saves(monkeypatch)
        masks = np.zeros((10, 10), dtype=int)
        masks[2:5, 2:5] = 1
        fig1, ax1 = plt.subplots()
        fig2 = plt.figure()
        sp.viz.show_masks(masks, ax=ax1, save=str(tmp_path / "m.png"))
        assert saved == [fig1]
        plt.close(fig1)
        plt.close(fig2)
