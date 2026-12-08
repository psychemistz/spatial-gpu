"""Tests for spatial graph operations."""

import numpy as np
import pytest
from scipy import sparse

from tests._gpu import gpu_available as _gpu_available  # noqa: F401

# Skip if dependencies not available
pytest.importorskip("anndata")
pytest.importorskip("scanpy")


@pytest.fixture
def synthetic_adata():
    """Create synthetic AnnData for testing."""
    import anndata as ad

    n_cells = 500
    n_genes = 50

    # Random count matrix
    X = sparse.random(n_cells, n_genes, density=0.3, format="csr")

    # Random spatial coordinates
    coords = np.random.rand(n_cells, 2) * 1000

    # Random clusters
    clusters = np.random.choice(["A", "B", "C", "D"], size=n_cells)

    import pandas as pd

    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(
            {"cluster": pd.Categorical(clusters)},
            index=[f"cell_{i}" for i in range(n_cells)],
        ),
    )
    adata.obsm["spatial"] = coords

    return adata


class TestSpatialNeighbors:
    """Tests for spatial_neighbors function."""

    def test_knn_graph(self, synthetic_adata):
        """Test k-nearest neighbors graph construction."""
        import spatialgpu as sp

        sp.graph.spatial_neighbors(synthetic_adata, n_neighbors=6)

        assert "spatial_connectivities" in synthetic_adata.obsp
        assert "spatial_distances" in synthetic_adata.obsp

        conn = synthetic_adata.obsp["spatial_connectivities"]
        assert conn.shape == (500, 500)
        assert sparse.issparse(conn)

    def test_radius_graph(self, synthetic_adata):
        """Test radius-based graph construction."""
        import spatialgpu as sp

        sp.graph.spatial_neighbors(synthetic_adata, radius=100.0)

        assert "spatial_connectivities" in synthetic_adata.obsp
        conn = synthetic_adata.obsp["spatial_connectivities"]
        assert conn.shape == (500, 500)

    def test_copy_mode(self, synthetic_adata):
        """Test copy=True returns new AnnData."""
        import spatialgpu as sp

        result = sp.graph.spatial_neighbors(synthetic_adata, n_neighbors=6, copy=True)

        assert result is not synthetic_adata
        assert "spatial_connectivities" in result.obsp
        assert "spatial_connectivities" not in synthetic_adata.obsp


class TestKNNGraph:
    """Tests for knn_graph function."""

    def test_basic(self):
        """Test basic kNN graph construction."""
        import spatialgpu as sp

        coords = np.random.rand(100, 2) * 100
        conn, dist = sp.graph.knn_graph(coords, n_neighbors=5)

        assert conn.shape == (100, 100)
        assert dist.shape == (100, 100)

        # Each cell should have approximately n_neighbors connections
        n_connections = np.array(conn.sum(axis=1)).flatten()
        assert np.mean(n_connections) >= 5

    def test_set_diag(self):
        """Test diagonal setting."""
        import spatialgpu as sp

        coords = np.random.rand(50, 2)
        conn, _ = sp.graph.knn_graph(coords, n_neighbors=5, set_diag=True)

        diag = conn.diagonal()
        assert np.all(diag == 1)


class TestRadiusGraph:
    """Tests for radius_graph function."""

    def test_basic(self):
        """Test basic radius graph construction."""
        import spatialgpu as sp

        # Create grid of points
        x = np.arange(10)
        y = np.arange(10)
        xx, yy = np.meshgrid(x, y)
        coords = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(float)

        conn, dist = sp.graph.radius_graph(coords, radius=1.5)

        assert conn.shape == (100, 100)
        # Each interior point should have 4 neighbors (up, down, left, right)


class TestDelaunayGraph:
    """Tests for delaunay_graph function."""

    def test_basic(self):
        """Test Delaunay triangulation graph."""
        import spatialgpu as sp

        coords = np.random.rand(50, 2) * 100
        conn, dist = sp.graph.delaunay_graph(coords)

        assert conn.shape == (50, 50)
        assert sparse.issparse(conn)

    def test_requires_2d(self):
        """Test error on 3D coordinates."""
        import spatialgpu as sp

        coords = np.random.rand(50, 3)
        with pytest.raises(ValueError, match="2D coordinates"):
            sp.graph.delaunay_graph(coords)


class TestNhoodEnrichment:
    """Tests for nhood_enrichment function."""

    def test_basic(self, synthetic_adata):
        """Test neighborhood enrichment calculation."""
        import spatialgpu as sp

        sp.graph.spatial_neighbors(synthetic_adata, n_neighbors=6)
        sp.graph.nhood_enrichment(
            synthetic_adata,
            cluster_key="cluster",
            n_perms=50,
            show_progress=False,
        )

        key = "cluster_nhood_enrichment"
        assert key in synthetic_adata.uns
        assert "zscore" in synthetic_adata.uns[key]
        assert "count" in synthetic_adata.uns[key]

        zscore = synthetic_adata.uns[key]["zscore"]
        assert zscore.shape == (4, 4)  # 4 clusters

    def test_copy_mode(self, synthetic_adata):
        """Test copy=True returns results."""
        import spatialgpu as sp

        sp.graph.spatial_neighbors(synthetic_adata, n_neighbors=6)
        zscore, count = sp.graph.nhood_enrichment(
            synthetic_adata,
            cluster_key="cluster",
            n_perms=10,
            copy=True,
            show_progress=False,
        )

        assert zscore.shape == (4, 4)
        assert count.shape == (4, 4)


class TestCoOccurrence:
    """Tests for co_occurrence function."""

    def test_basic(self, synthetic_adata):
        """Test co-occurrence calculation."""
        import spatialgpu as sp

        occurrence, intervals = sp.graph.co_occurrence(
            synthetic_adata,
            cluster_key="cluster",
            n_splits=10,
            copy=True,
            show_progress=False,
        )

        assert occurrence.shape[0] == 4  # clusters
        assert occurrence.shape[1] == 4  # clusters
        assert occurrence.shape[2] == 10  # bins


class TestRipley:
    """Tests for Ripley's statistics."""

    def test_basic(self, synthetic_adata):
        """Test Ripley's L function."""
        import spatialgpu as sp

        result = sp.graph.ripley(
            synthetic_adata,
            mode="L",
            n_simulations=10,
            n_radii=20,
            copy=True,
            show_progress=False,
        )

        assert "radii" in result
        assert "stats" in result
        assert "observed" in result["stats"]
        assert len(result["radii"]) == 20


class TestInteractionMatrix:
    """Tests for interaction_matrix function."""

    def test_basic(self, synthetic_adata):
        """Test interaction matrix calculation."""
        import spatialgpu as sp

        sp.graph.spatial_neighbors(synthetic_adata, n_neighbors=6)
        interaction = sp.graph.interaction_matrix(
            synthetic_adata,
            cluster_key="cluster",
            copy=True,
        )

        assert interaction.shape == (4, 4)


@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param(
            "gpu",
            marks=pytest.mark.skipif(not _gpu_available(), reason="No GPU"),
        ),
    ],
)
def test_knn_one_directional_edge_keeps_true_distance(backend):
    import spatialgpu as sp
    from spatialgpu.graph.neighbors import knn_graph

    # k=1: 0<->1 mutual (d=1); 2->1 only (d=9)
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
    try:
        sp.set_backend(backend)
        _, dist = knn_graph(coords, n_neighbors=1, symmetric=True)
        _, directed = knn_graph(coords, n_neighbors=1)
    finally:
        sp.set_backend("auto")
    dist = dist.toarray()
    np.testing.assert_allclose(dist, dist.T)
    assert dist[1, 2] == pytest.approx(9.0)
    assert dist[0, 1] == pytest.approx(1.0)
    # Directed default (N5): only 2 -> 1 exists
    directed = directed.toarray()
    assert directed[2, 1] == pytest.approx(9.0) and directed[1, 2] == 0


@pytest.mark.parametrize("mode", ["F", "G"])
def test_ripley_unimplemented_modes_raise(synthetic_adata, mode):
    import spatialgpu as sp

    with pytest.raises(NotImplementedError):
        sp.graph.ripley(synthetic_adata, cluster_key="cluster", mode=mode, copy=True)


@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param(
            "gpu",
            marks=pytest.mark.skipif(not _gpu_available(), reason="No GPU"),
        ),
    ],
)
def test_knn_no_self_loops_with_duplicate_coords(backend):
    import spatialgpu as sp
    from spatialgpu.graph.neighbors import knn_graph

    coords = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 0.0], [9.0, 0.0], [0.0, 0.0]])
    try:
        sp.set_backend(backend)
        conn, _ = knn_graph(coords, n_neighbors=2)
    finally:
        sp.set_backend("auto")
    assert conn.diagonal().sum() == 0


@pytest.mark.skipif(not _gpu_available(), reason="No GPU")
def test_knn_gpu_matches_cpu_at_large_coordinates():
    """float32 GPU distances must not drop true neighbours at Xenium scale."""
    import spatialgpu as sp
    from spatialgpu.graph.neighbors import knn_graph

    rng = np.random.default_rng(0)
    coords = rng.uniform(0, 20000, (2000, 2))
    try:
        sp.set_backend("cpu")
        conn_cpu, dist_cpu = knn_graph(coords, n_neighbors=6)
        sp.set_backend("gpu")
        conn_gpu, dist_gpu = knn_graph(coords, n_neighbors=6)
    finally:
        sp.set_backend("auto")
    assert conn_gpu.diagonal().sum() == 0
    assert (conn_gpu != conn_cpu).nnz == 0
    assert abs(dist_gpu - dist_cpu).max() < 1e-6


@pytest.mark.parametrize(
    "func",
    [
        "nhood_enrichment",
        "co_occurrence",
        "interaction_matrix",
        "centrality_scores",
        "ripley",
    ],
)
def test_missing_cluster_labels_raise(synthetic_adata, func):
    import spatialgpu as sp

    sp.graph.spatial_neighbors(synthetic_adata, n_neighbors=6)
    labels = synthetic_adata.obs["cluster"].copy()
    labels.iloc[:5] = np.nan
    synthetic_adata.obs["cluster"] = labels
    kwargs = {"nhood_enrichment": {"n_perms": 5}, "ripley": {"n_simulations": 2}}
    with pytest.raises(ValueError, match="missing"):
        getattr(sp.graph, func)(
            synthetic_adata, cluster_key="cluster", copy=True, **kwargs.get(func, {})
        )


class TestCoOccurrenceMatchesSquidpy:
    """co_occurrence is documented as a drop-in for squidpy.gr.co_occurrence."""

    @staticmethod
    def _adata(n=300, seed=0):
        import anndata as ad
        import pandas as pd

        rng = np.random.default_rng(seed)
        # Integer coordinates: squared distances are exact in squidpy's float32
        coords = rng.integers(0, 1000, (n, 2)).astype(np.float64)
        clusters = pd.Categorical(rng.choice(["A", "B", "C"], n))
        adata = ad.AnnData(X=np.zeros((n, 1)), obs=pd.DataFrame({"cluster": clusters}))
        adata.obs_names = [f"c{i}" for i in range(n)]
        adata.obsm["spatial"] = coords
        return adata

    @pytest.mark.parametrize(
        "backend",
        [
            "cpu",
            pytest.param(
                "gpu", marks=pytest.mark.skipif(not _gpu_available(), reason="No GPU")
            ),
        ],
    )
    @pytest.mark.parametrize("interval", [None, [5.0, 50.0, 120.0, 300.0]])
    def test_matches_squidpy(self, interval, backend):
        import squidpy as sq

        import spatialgpu as sp

        adata = self._adata()
        kw = {} if interval is None else {"interval": interval}
        ref_occ, ref_int = sq.gr.co_occurrence(adata, "cluster", copy=True, **kw)
        sp.set_backend(backend)
        try:
            occ, intervals = sp.graph.co_occurrence(
                adata, "cluster", copy=True, show_progress=False, **kw
            )
        finally:
            sp.set_backend("auto")
        np.testing.assert_allclose(intervals, ref_int, rtol=1e-6)
        assert occ.shape == ref_occ.shape
        np.testing.assert_allclose(occ, ref_occ, rtol=1e-5, atol=1e-8)

    def test_stored_for_plotting(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        import spatialgpu as sp

        adata = self._adata()
        sp.graph.co_occurrence(adata, "cluster", n_splits=8, show_progress=False)
        data = adata.uns["cluster_co_occurrence"]
        assert data["occ"].shape == (3, 3, 8) and len(data["interval"]) == 9
        sp.viz.co_occurrence_plot(adata, cluster_key="cluster")
        plt.close("all")


class TestCosineTransform:
    """H7: transform="cosine" = squidpy's cosine similarity of adjacency rows."""

    @staticmethod
    def _adata(offset=0.0):
        import anndata as ad
        import pandas as pd

        rng = np.random.default_rng(0)
        a = ad.AnnData(
            X=np.zeros((60, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(60)])
        )
        a.obsm["spatial"] = rng.uniform(0, 100, (60, 2)) + offset
        return a

    def test_matches_squidpy_definition(self):
        try:  # squidpy >= 1.8 moved it from gr._build to gr.neighbors
            from squidpy.gr.neighbors import _transform_a_cosine
        except ImportError:
            from squidpy.gr._build import _transform_a_cosine

        import spatialgpu as sp

        plain = self._adata()
        sp.graph.spatial_neighbors(plain, n_neighbors=6)
        cos = self._adata()
        sp.graph.spatial_neighbors(cos, n_neighbors=6, transform="cosine")
        expected = _transform_a_cosine(plain.obsp["spatial_connectivities"])
        got = cos.obsp["spatial_connectivities"]
        np.testing.assert_allclose(got.toarray(), expected.toarray(), atol=1e-12)

    def test_translation_invariant(self):
        import spatialgpu as sp

        a, b = self._adata(), self._adata(offset=1000.0)
        sp.graph.spatial_neighbors(a, n_neighbors=6, transform="cosine")
        sp.graph.spatial_neighbors(b, n_neighbors=6, transform="cosine")
        np.testing.assert_allclose(
            a.obsp["spatial_connectivities"].toarray(),
            b.obsp["spatial_connectivities"].toarray(),
            atol=1e-12,
        )


class TestRadiusGraphGpuLogic:
    """H6: the GPU radius graph (run on NumPy) must equal the CPU graph."""

    @staticmethod
    def _coords():
        rng = np.random.default_rng(0)
        pts = rng.uniform(5000, 12000, (1500, 2))  # Xenium-scale coordinates
        pts[1] = pts[0]  # a coincident pair of distinct cells
        return pts

    @pytest.mark.parametrize(
        "xp_name",
        [
            "numpy",
            pytest.param(
                "cupy", marks=pytest.mark.skipif(not _gpu_available(), reason="No GPU")
            ),
        ],
    )
    def test_matches_cpu_at_large_coordinates(self, xp_name):
        import importlib

        from spatialgpu.graph.neighbors import _radius_graph_cpu, _radius_graph_gpu

        xp = importlib.import_module(xp_name)
        pts = self._coords()
        conn_cpu, dist_cpu = _radius_graph_cpu(pts, radius=150.0)
        conn, dist = _radius_graph_gpu(pts, radius=150.0, xp=xp)
        assert conn.diagonal().sum() == 0
        assert (conn != conn_cpu).nnz == 0
        assert dist.nnz == dist_cpu.nnz
        assert abs(dist - dist_cpu).max() < 1e-9


class TestNhoodCounts:
    """H10: counts are exact integers and independent of the sparse format."""

    @staticmethod
    def _adata_with_graph():
        import anndata as ad
        import pandas as pd

        rng = np.random.default_rng(0)
        n = 200
        a = ad.AnnData(
            X=np.zeros((n, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)])
        )
        a.obs["cluster"] = pd.Categorical(rng.choice(["A", "B", "C"], n))
        a.obsm["spatial"] = rng.uniform(0, 100, (n, 2))
        return a

    def test_counts_equal_across_sparse_formats(self):
        import spatialgpu as sp

        base = self._adata_with_graph()
        sp.graph.spatial_neighbors(base, n_neighbors=6)
        csr = sparse.csr_matrix(base.obsp["spatial_connectivities"])
        explicit_zero = csr.copy()
        explicit_zero.data = explicit_zero.data.copy()
        explicit_zero.data[:5] = 0.0  # stored zeros are not edges

        results = {}
        for name, adj in {
            "csr": csr,
            "csc": csr.tocsc(),
        }.items():
            base.obsp["spatial_connectivities"] = adj
            _, count = sp.graph.nhood_enrichment(
                base, "cluster", n_perms=3, seed=0, copy=True, show_progress=False
            )
            results[name] = count
        assert np.issubdtype(results["csr"].dtype, np.integer)
        np.testing.assert_array_equal(results["csc"], results["csr"])
        assert results["csr"].sum() == csr.nnz

        base.obsp["spatial_connectivities"] = explicit_zero
        _, count = sp.graph.nhood_enrichment(
            base, "cluster", n_perms=3, seed=0, copy=True, show_progress=False
        )
        assert count.sum() == csr.nnz - 5


def test_betweenness_reproducible_on_large_graph():
    """M14: betweenness samples k=1000 nodes above 1000 cells; must be seeded."""
    import anndata as ad
    import pandas as pd

    import spatialgpu as sp

    rng = np.random.default_rng(0)
    n = 1100
    a = ad.AnnData(
        X=np.zeros((n, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)])
    )
    a.obs["cluster"] = pd.Categorical(rng.choice(["A", "B"], n))
    a.obsm["spatial"] = rng.uniform(0, 300, (n, 2))
    sp.graph.spatial_neighbors(a, n_neighbors=6)
    r1 = sp.graph.centrality_scores(
        a, "cluster", score_types=("betweenness",), copy=True
    )
    r2 = sp.graph.centrality_scores(
        a, "cluster", score_types=("betweenness",), copy=True
    )
    np.testing.assert_array_equal(r1["betweenness"], r2["betweenness"])


def test_ripley_small_categories_give_nan_with_warning():
    """M15: an empty or single-cell category must not crash ripley."""
    import anndata as ad
    import pandas as pd

    import spatialgpu as sp

    rng = np.random.default_rng(0)
    n = 80
    a = ad.AnnData(
        X=np.zeros((n, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)])
    )
    labels = np.array(["A"] * 79 + ["Solo"])
    a.obs["cluster"] = pd.Categorical(labels, categories=["A", "Solo", "Empty"])
    a.obsm["spatial"] = rng.uniform(0, 100, (n, 2))
    with pytest.warns(UserWarning, match="fewer than 2"):
        out = sp.graph.ripley(
            a,
            cluster_key="cluster",
            mode="L",
            n_simulations=3,
            n_radii=5,
            seed=0,
            copy=True,
            show_progress=False,
        )
    stats = out["stats"]
    assert set(stats) == {"A", "Solo", "Empty"}
    assert np.isfinite(stats["A"]["observed"]).all()
    for cat in ("Solo", "Empty"):
        assert np.isnan(stats[cat]["observed"]).all()
        assert len(stats[cat]["observed"]) == 5


class TestRipleyNullWindow:
    """D-M4: each category's null is drawn in the tissue window (as squidpy),
    not in the category's own bounding box."""

    @staticmethod
    def _adata():
        import anndata as ad
        import pandas as pd

        rng = np.random.default_rng(0)
        n_bg, n_a = 300, 60
        bg = rng.uniform(0, 100, (n_bg, 2))  # the tissue
        a = rng.uniform(0, 15, (n_a, 2))  # category A: random inside one corner
        adata = ad.AnnData(
            X=np.zeros((n_bg + n_a, 1)),
            obs=pd.DataFrame(index=[f"c{i}" for i in range(n_bg + n_a)]),
        )
        adata.obsm["spatial"] = np.vstack([bg, a])
        adata.obs["cat"] = pd.Categorical(["bg"] * n_bg + ["A"] * n_a)
        return adata

    def test_corner_category_is_clustered(self):
        import spatialgpu as sp

        out = sp.graph.ripley(
            self._adata(),
            cluster_key="cat",
            mode="L",
            radii=np.linspace(0, 10, 11),
            n_simulations=20,
            seed=0,
            copy=True,
        )["stats"]["A"]
        # Against the tissue window the corner cluster is far above the null
        assert (out["observed"][3:] > out["simulated_hi"][3:]).all()


class TestSquidpyAlignment:
    """D-M6: unsupported squidpy options raise; percentile and
    interaction_matrix follow squidpy's definitions."""

    @staticmethod
    def _adata(n=200, seed=0):
        import anndata as ad
        import pandas as pd

        rng = np.random.default_rng(seed)
        a = ad.AnnData(
            X=np.zeros((n, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)])
        )
        a.obsm["spatial"] = rng.uniform(0, 100, (n, 2))
        a.obs["cl"] = pd.Categorical(rng.choice(list("ABC"), n))
        return a

    @pytest.mark.parametrize("kwargs", [{"coord_type": "grid"}, {"n_rings": 2}])
    def test_unsupported_options_raise(self, kwargs):
        import spatialgpu as sp

        with pytest.raises(NotImplementedError):
            sp.graph.spatial_neighbors(self._adata(), **kwargs)

    @pytest.mark.parametrize("build", [{"n_neighbors": 8}, {"radius": 15.0}])
    def test_percentile_prunes_long_edges(self, build):
        """squidpy's PercentilePostprocessor: drop edges longer than the
        given percentile of the graph's edge distances."""
        import spatialgpu as sp

        full, pruned = self._adata(), self._adata()
        sp.graph.spatial_neighbors(full, **build)
        sp.graph.spatial_neighbors(pruned, percentile=50, **build)
        d = full.obsp["spatial_distances"].tocoo()
        off = d.row != d.col
        threshold = np.percentile(d.data[off], 50)
        keep = off & (d.data <= threshold)
        expected = set(zip(d.row[keep], d.col[keep]))
        p = pruned.obsp["spatial_connectivities"].tocoo()
        assert set(zip(p.row, p.col)) == expected
        assert 0 < len(expected) < off.sum()
        pd_ = pruned.obsp["spatial_distances"]
        assert pd_.max() <= threshold

    @pytest.mark.parametrize("normalized", [False, True])
    def test_interaction_matrix_matches_squidpy(self, normalized):
        sq = pytest.importorskip("squidpy")
        import spatialgpu as sp

        a = self._adata()
        sp.graph.spatial_neighbors(a, n_neighbors=6)
        expected = sq.gr.interaction_matrix(
            a.copy(), "cl", normalized=normalized, copy=True
        )
        got = sp.graph.interaction_matrix(a, "cl", normalized=normalized, copy=True)
        np.testing.assert_allclose(got, expected)

    def test_interaction_matrix_default_is_counts(self):
        import spatialgpu as sp

        a = self._adata()
        sp.graph.spatial_neighbors(a, n_neighbors=6)
        default = sp.graph.interaction_matrix(a, "cl", copy=True)
        counts = sp.graph.interaction_matrix(a, "cl", normalized=False, copy=True)
        np.testing.assert_array_equal(default, counts)
        assert default.sum() == a.obsp["spatial_connectivities"].nnz


class TestKnnDirection:
    """N5: the kNN graph is directed by default (k out-edges per cell, as
    squidpy); symmetric=True gives the union of both directions."""

    @staticmethod
    def _adata(n=300, seed=1):
        import anndata as ad
        import pandas as pd

        rng = np.random.default_rng(seed)
        a = ad.AnnData(
            X=np.zeros((n, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)])
        )
        xy = rng.uniform(0, 100, (n, 2))
        xy[:60] = rng.normal(25, 3, (60, 2))  # uneven density
        a.obsm["spatial"] = xy
        a.obs["cl"] = pd.Categorical(
            np.where(np.arange(n) < 60, "B", rng.choice(list("ACD"), n))
        )
        return a

    def test_default_is_directed_k_out_edges(self):
        import spatialgpu as sp

        a = self._adata()
        sp.graph.spatial_neighbors(a, n_neighbors=6)
        g = a.obsp["spatial_connectivities"].tocsr()
        assert (g.getnnz(axis=1) == 6).all()
        assert (g != g.T).nnz > 0

    def test_symmetric_option_is_union(self):
        import spatialgpu as sp

        d, s = self._adata(), self._adata()
        sp.graph.spatial_neighbors(d, n_neighbors=6)
        sp.graph.spatial_neighbors(s, n_neighbors=6, symmetric=True)
        gd = d.obsp["spatial_connectivities"]
        gs = s.obsp["spatial_connectivities"]
        assert (gs != gd.maximum(gd.T)).nnz == 0
        dd, ds = d.obsp["spatial_distances"], s.obsp["spatial_distances"]
        assert abs(ds - dd.maximum(dd.T)).max() == 0

    def test_matches_squidpy_graph_and_interactions(self):
        sq = pytest.importorskip("squidpy")
        import spatialgpu as sp

        ours, ref = self._adata(), self._adata()
        sp.graph.spatial_neighbors(ours, n_neighbors=6)
        sq.gr.spatial_neighbors(ref, coord_type="generic", n_neighs=6)
        for key in ("spatial_connectivities", "spatial_distances"):
            diff = abs(ours.obsp[key] - ref.obsp[key])
            assert diff.max() < 1e-9, key
        np.testing.assert_array_equal(
            sp.graph.interaction_matrix(ours, "cl", copy=True),
            sq.gr.interaction_matrix(ref, "cl", copy=True),
        )
