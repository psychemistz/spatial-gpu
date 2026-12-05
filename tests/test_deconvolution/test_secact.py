"""Tests for SecAct analysis and visualization functions."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from spatialgpu.deconvolution.secact import (
    _ensure_secact,
    _get_expression_matrix,
    _normalize_tpm,
    _rm_duplicates,
    _scalar1,
    secact_coxph_regression,
    secact_pattern_genes,
    secact_signaling_patterns,
    secact_signaling_velocity,
    secact_spatial_ccc,
    secact_survival_data,
)
from spatialgpu.deconvolution.visualization_secact import (
    visualize_secact_bar,
    visualize_secact_dotplot,
    visualize_secact_heatmap,
    visualize_secact_heatmap_activity,
    visualize_secact_lollipop,
    visualize_secact_velocity,
)
from tests._gpu import skipno_gpu


@pytest.fixture
def mock_adata_secact():
    """Create a minimal AnnData with SecAct results for testing."""
    import anndata as ad
    from scipy.sparse import csr_matrix

    n_spots = 100
    n_genes = 200
    rng = np.random.default_rng(42)

    X = csr_matrix(rng.poisson(5, (n_spots, n_genes)).astype(np.float64))

    spot_ids = [f"spot_{i}" for i in range(n_spots)]
    gene_names = [f"Gene{i}" for i in range(n_genes)]

    # Add some "secreted protein" names
    sp_names = ["TGFB1", "IL6", "VEGFA", "CCL2", "CXCL12"]
    for i, sp in enumerate(sp_names):
        gene_names[i] = sp

    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(
            {
                "coordinate_x_um": rng.uniform(0, 1000, n_spots),
                "coordinate_y_um": rng.uniform(0, 1000, n_spots),
                "cell_type": rng.choice(["TypeA", "TypeB", "TypeC"], n_spots),
            },
            index=spot_ids,
        ),
        var=pd.DataFrame(index=gene_names),
    )

    # Add SecAct activity results
    zscore = pd.DataFrame(
        rng.standard_normal((len(sp_names), n_spots)),
        index=sp_names,
        columns=spot_ids,
    )
    pvalue = pd.DataFrame(
        rng.uniform(0, 1, (len(sp_names), n_spots)),
        index=sp_names,
        columns=spot_ids,
    )

    adata.uns["spacet"] = {
        "SecAct_output": {
            "SecretedProteinActivity": {
                "zscore": zscore,
                "pvalue": pvalue,
            }
        }
    }

    return adata


@pytest.fixture
def mock_ccc_adata(mock_adata_secact):
    """AnnData with CCC results added."""
    adata = mock_adata_secact
    ccc_data = pd.DataFrame(
        {
            "sender": ["TypeA", "TypeB", "TypeA", "TypeC", "TypeB"],
            "secretedProtein": ["TGFB1", "IL6", "VEGFA", "TGFB1", "CCL2"],
            "receiver": ["TypeB", "TypeC", "TypeC", "TypeA", "TypeA"],
            "sender_count": [33, 34, 33, 33, 34],
            "receiver_count": [34, 33, 33, 33, 33],
            "neighboringCellPairs": [50, 40, 45, 35, 42],
            "communicatingCellPairs": [20, 15, 18, 12, 16],
            "ratio": [0.4, 0.375, 0.4, 0.343, 0.381],
            "pv": [0.001, 0.005, 0.002, 0.01, 0.003],
            "pv_adj": [0.005, 0.008, 0.005, 0.01, 0.005],
        }
    )
    adata.uns["spacet"]["SecAct_output"]["SecretedProteinCCC"] = ccc_data
    return adata


class TestHelpers:
    def test_ensure_secact_creates_namespace(self):
        import anndata as ad

        adata = ad.AnnData()
        result = _ensure_secact(adata)
        assert isinstance(result, dict)
        assert "SecAct_output" in adata.uns["spacet"]

    def test_ensure_secact_existing(self):
        import anndata as ad

        adata = ad.AnnData()
        adata.uns["spacet"] = {"SecAct_output": {"key": "val"}}
        result = _ensure_secact(adata)
        assert result["key"] == "val"

    def test_get_expression_matrix(self, mock_adata_secact):
        expr = _get_expression_matrix(mock_adata_secact)
        assert isinstance(expr, pd.DataFrame)
        assert expr.shape == (200, 100)  # genes × spots
        assert expr.index[0] == "TGFB1"

    def test_normalize_tpm(self):
        df = pd.DataFrame(
            {"s1": [10, 20, 30], "s2": [5, 10, 15]},
            index=["g1", "g2", "g3"],
        )
        result = _normalize_tpm(df, scale_factor=1e5)
        assert result.shape == df.shape
        # After TPM: each column sums to scale_factor (before log)
        # log2(val + 1) should be > 0 for non-zero values
        assert (result.values >= 0).all()

    def test_rm_duplicates(self):
        df = pd.DataFrame(
            {"s1": [10, 20, 5], "s2": [1, 2, 3]},
            index=["A", "B", "A"],
        )
        result = _rm_duplicates(df)
        assert len(result) == 2
        assert "A" in result.index
        assert "B" in result.index

    def test_scalar1(self):
        v = np.array([3.0, 4.0])
        result = _scalar1(v)
        np.testing.assert_allclose(np.linalg.norm(result), 1.0)

    def test_scalar1_zero(self):
        v = np.array([0.0, 0.0])
        result = _scalar1(v)
        np.testing.assert_array_equal(result, v)


class TestSignalingPatterns:
    def test_basic(self, mock_adata_secact):
        result = secact_signaling_patterns(mock_adata_secact, k=2, seed=42)
        # May or may not have patterns depending on filter
        # The function should not error
        assert result is mock_adata_secact
        assert "SecAct_output" in result.uns["spacet"]

    def test_pattern_genes(self, mock_adata_secact):
        # Add pattern results manually
        W = pd.DataFrame(
            [[0.5, 0.1], [0.2, 0.8], [0.7, 0.3]],
            index=["TGFB1", "IL6", "VEGFA"],
            columns=["1", "2"],
        )
        H = pd.DataFrame(
            np.random.rand(2, 100),
            index=["1", "2"],
            columns=mock_adata_secact.obs_names,
        )
        mock_adata_secact.uns["spacet"]["SecAct_output"]["pattern"] = {
            "weight_W": W,
            "signal_H": H,
            "ccc_SP": pd.DataFrame(),
        }

        result = secact_pattern_genes(mock_adata_secact, n=1)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0


class TestSignalingVelocity:
    def test_basic(self, mock_adata_secact):
        result = secact_signaling_velocity(
            mock_adata_secact, gene="TGFB1", signal_mode="receiving"
        )
        assert "arrows" in result
        assert "points" in result
        assert isinstance(result["arrows"], pd.DataFrame)
        assert isinstance(result["points"], pd.DataFrame)
        assert result["gene"] == "TGFB1"
        assert result["signal_mode"] == "receiving"

    def test_sending_mode(self, mock_adata_secact):
        result = secact_signaling_velocity(
            mock_adata_secact, gene="TGFB1", signal_mode="sending"
        )
        assert result["signal_mode"] == "sending"

    def test_missing_gene(self, mock_adata_secact):
        result = secact_signaling_velocity(
            mock_adata_secact, gene="NONEXISTENT", signal_mode="receiving"
        )
        # Should not error, just produce empty arrows
        assert len(result["arrows"]) == 0


def _drop_first_activity_spot(adata):
    spa = adata.uns["spacet"]["SecAct_output"]["SecretedProteinActivity"]
    for key in ("zscore", "pvalue"):
        spa[key] = spa[key].iloc[:, 1:]


class TestPartialActivitySpots:
    """Activity covering a non-prefix subset of spots must align by name."""

    def test_velocity_matches_subset_adata(self, mock_adata_secact):
        _drop_first_activity_spot(mock_adata_secact)
        subset = mock_adata_secact[1:].copy()
        got = secact_signaling_velocity(
            mock_adata_secact, gene="TGFB1", signal_mode="receiving"
        )
        expected = secact_signaling_velocity(
            subset, gene="TGFB1", signal_mode="receiving"
        )
        assert len(expected["arrows"]) > 0
        pd.testing.assert_frame_equal(
            got["arrows"].reset_index(drop=True),
            expected["arrows"].reset_index(drop=True),
        )

    def test_patterns_runs(self, mock_adata_secact):
        _drop_first_activity_spot(mock_adata_secact)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            secact_signaling_patterns(mock_adata_secact, k=2, seed=42)


class TestSpatialCCC:
    def test_basic(self, mock_adata_secact):
        result = secact_spatial_ccc(
            mock_adata_secact,
            cell_type_col="cell_type",
            radius=500.0,
            n_background=100,
        )
        secact_out = result.uns["spacet"]["SecAct_output"]
        assert "SecretedProteinCCC" in secact_out
        assert "ccc_SP" in secact_out

    def test_no_activity(self):
        import anndata as ad

        adata = ad.AnnData()
        adata.uns["spacet"] = {"SecAct_output": {}}
        with pytest.raises(ValueError, match="Run secact_inference"):
            secact_spatial_ccc(adata, cell_type_col="ct")


class TestCoxPH:
    def test_basic(self):
        pytest.importorskip("lifelines")
        rng = np.random.default_rng(42)
        activity = pd.DataFrame(
            rng.standard_normal((5, 50)),
            index=[f"P{i}" for i in range(5)],
            columns=[f"S{i}" for i in range(50)],
        )
        survival = pd.DataFrame(
            {
                "Time": rng.uniform(1, 100, 50),
                "Event": rng.choice([0, 1], 50),
            },
            index=[f"S{i}" for i in range(50)],
        )
        result = secact_coxph_regression(activity, survival)
        assert isinstance(result, pd.DataFrame)
        assert "risk_score_z" in result.columns
        assert "p_value" in result.columns
        assert len(result) == 5

    def test_no_overlap(self):
        pytest.importorskip("lifelines")
        activity = pd.DataFrame(
            np.zeros((2, 3)),
            index=["P1", "P2"],
            columns=["A", "B", "C"],
        )
        survival = pd.DataFrame(
            {"Time": [1, 2], "Event": [1, 0]},
            index=["X", "Y"],
        )
        with pytest.raises(ValueError, match="No overlapping"):
            secact_coxph_regression(activity, survival)


class TestCoxPHFailures:
    """Only non-estimable proteins become NaN; input errors raise."""

    @staticmethod
    def _data(n=50, seed=0):
        rng = np.random.default_rng(seed)
        samples = [f"S{i}" for i in range(n)]
        activity = pd.DataFrame(
            rng.standard_normal((3, n)), index=["P0", "P1", "P2"], columns=samples
        )
        survival = pd.DataFrame(
            {"Time": rng.uniform(1, 100, n), "Event": rng.choice([0, 1], n)},
            index=samples,
        )
        return activity, survival

    def test_missing_event_column_raises(self):
        pytest.importorskip("lifelines")
        activity, survival = self._data()
        with pytest.raises(ValueError, match="Event"):
            secact_coxph_regression(activity, survival.drop(columns="Event"))

    def test_constant_protein_is_nan_with_warning(self):
        pytest.importorskip("lifelines")
        activity, survival = self._data()
        activity.loc["P1"] = 1.0
        with pytest.warns(UserWarning, match="P1"):
            result = secact_coxph_regression(activity, survival)
        assert np.isnan(result.loc["P1", "risk_score_z"])
        assert np.isfinite(result.loc[["P0", "P2"], "risk_score_z"]).all()

    def test_missing_activity_values_are_dropped_like_r(self):
        pytest.importorskip("lifelines")
        from lifelines import CoxPHFitter

        activity, survival = self._data()
        activity.loc["P0", "S3"] = np.nan
        result = secact_coxph_regression(activity, survival)
        comb = survival.assign(Act=activity.loc["P0"]).dropna()
        expected = CoxPHFitter().fit(comb, "Time", "Event").summary.loc["Act", "z"]
        assert result.loc["P0", "risk_score_z"] == pytest.approx(expected)


class TestSurvivalData:
    def test_basic(self):
        pytest.importorskip("lifelines")
        rng = np.random.default_rng(42)
        activity = pd.DataFrame(
            rng.standard_normal((3, 50)),
            index=["P1", "P2", "P3"],
            columns=[f"S{i}" for i in range(50)],
        )
        survival = pd.DataFrame(
            {
                "Time": rng.uniform(1, 100, 50),
                "Event": rng.choice([0, 1], 50),
            },
            index=[f"S{i}" for i in range(50)],
        )
        result = secact_survival_data(activity, survival, protein="P1")
        assert "high" in result
        assert "low" in result
        assert "logrank_p" in result
        assert result["protein"] == "P1"
        assert len(result["high"]) + len(result["low"]) == 50


class TestPatternGenesBounds:
    """M9: pattern numbers are 1-based; out-of-range n must raise."""

    @pytest.mark.parametrize("n", [0, -1, 3])
    def test_out_of_range_raises(self, mock_adata_secact, n):
        W = pd.DataFrame(
            [[0.5, 0.1], [0.2, 0.8], [0.7, 0.3]],
            index=["TGFB1", "IL6", "VEGFA"],
            columns=["1", "2"],
        )
        mock_adata_secact.uns["spacet"]["SecAct_output"]["pattern"] = {"weight_W": W}
        with pytest.raises(ValueError, match="between 1 and 2"):
            secact_pattern_genes(mock_adata_secact, n=n)


class TestSurvivalDataMissing:
    """M4: samples with NaN activity are in neither group (like coxph's dropna)."""

    @pytest.mark.parametrize("cutoff", ["median", "tertile"])
    def test_nan_sample_excluded(self, cutoff):
        pytest.importorskip("lifelines")
        rng = np.random.default_rng(1)
        samples = [f"S{i}" for i in range(30)]
        activity = pd.DataFrame(rng.normal(size=(1, 30)), index=["P1"], columns=samples)
        activity.loc["P1", "S0"] = np.nan
        survival = pd.DataFrame(
            {"Time": rng.uniform(1, 100, 30), "Event": rng.choice([0, 1], 30)},
            index=samples,
        )
        res = secact_survival_data(activity, survival, protein="P1", cutoff=cutoff)
        assert "S0" not in res["high"].index
        assert "S0" not in res["low"].index


class TestSecActVisualization:
    def test_heatmap(self, mock_ccc_adata):
        fig = visualize_secact_heatmap(mock_ccc_adata)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_dotplot(self, mock_ccc_adata):
        fig = visualize_secact_dotplot(
            mock_ccc_adata,
            sender=["TypeA", "TypeB"],
            secreted_protein=["TGFB1", "IL6"],
            receiver=["TypeB", "TypeC"],
        )
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_heatmap_activity(self):
        data = pd.DataFrame(
            np.random.rand(5, 4),
            index=[f"P{i}" for i in range(5)],
            columns=[f"CT{j}" for j in range(4)],
        )
        fig = visualize_secact_heatmap_activity(data, title="Test")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_bar(self):
        data = pd.Series(
            {"TGFB1": 2.5, "IL6": -1.2, "VEGFA": 0.8, "CCL2": -0.5},
        )
        fig = visualize_secact_bar(data, title="Risk Scores")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_lollipop(self):
        data = pd.Series(
            {"TGFB1": 2.5, "IL6": -1.2, "VEGFA": 0.8},
        )
        fig = visualize_secact_lollipop(data, title="Lollipop")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_velocity(self, mock_adata_secact):
        # First compute velocity data
        secact_signaling_velocity(
            mock_adata_secact, gene="TGFB1", signal_mode="receiving"
        )
        fig = visualize_secact_velocity(
            mock_adata_secact, gene="TGFB1", signal_mode="receiving"
        )
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_velocity_arrow_color(self, mock_adata_secact):
        """M6: arrow_color is applied to the arrow markers."""
        from matplotlib.colors import to_rgba

        secact_signaling_velocity(
            mock_adata_secact, gene="TGFB1", signal_mode="receiving"
        )
        fig = visualize_secact_velocity(
            mock_adata_secact, gene="TGFB1", arrow_color="red"
        )
        from matplotlib.collections import PathCollection

        # Arrows are single-point scatters (the colorbar mesh is not a scatter)
        markers = [
            pc
            for ax in fig.axes
            for pc in ax.collections
            if isinstance(pc, PathCollection) and len(pc.get_offsets()) == 1
        ]
        assert markers, "no arrow markers drawn"
        red = to_rgba("red")
        assert all(np.allclose(pc.get_facecolor()[0][:3], red[:3]) for pc in markers)
        plt.close(fig)

    def test_velocity_no_data(self, mock_adata_secact):
        with pytest.raises(ValueError, match="No velocity data"):
            visualize_secact_velocity(mock_adata_secact, gene="NONEXISTENT")


class TestSpCorrelationFilter:
    """H4: the vectorized (GPU) Spearman filter must match scipy + BH."""

    @staticmethod
    def _data():
        rng = np.random.default_rng(0)
        spots = [f"s{i}" for i in range(80)]
        genes = [f"P{i}" for i in range(40)]
        act = pd.DataFrame(rng.normal(size=(40, 80)), index=genes, columns=spots)
        act.iloc[:15] = 0.0  # all-negative z-scores clipped to 0 -> constant rows
        expr = act * 0.5 + rng.normal(size=(40, 80))
        expr = expr.drop(index=["P39"])  # a protein with no expression row
        return act.clip(lower=0), expr

    def test_vectorized_matches_scipy(self):
        from spatialgpu.deconvolution.secact import _sp_correlation_filter

        act, expr = self._data()
        exact = _sp_correlation_filter(act, expr, vectorized=False, xp=np)
        fast = _sp_correlation_filter(act, expr, vectorized=True, xp=np)
        assert list(fast.index) == list(exact.index) == list(act.index)
        assert exact.loc["P0":"P14", "r"].isna().all()  # constant -> NaN, not in BH
        pd.testing.assert_series_equal(fast["r"], exact["r"], rtol=1e-9, atol=1e-12)
        pd.testing.assert_series_equal(
            fast["padj"], exact["padj"], rtol=1e-6, atol=1e-12
        )

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("cupy"), reason="CuPy not installed"
    )
    def test_cupy_matches_scipy(self):
        try:
            import cupy as cp

            cp.cuda.runtime.getDeviceCount()
        except Exception:
            pytest.skip("No GPU")
        from spatialgpu.deconvolution.secact import _sp_correlation_filter

        act, expr = self._data()
        exact = _sp_correlation_filter(act, expr, vectorized=False, xp=np)
        fast = _sp_correlation_filter(act, expr, vectorized=True, xp=cp)
        pd.testing.assert_series_equal(fast["r"], exact["r"], rtol=1e-9, atol=1e-12)
        pd.testing.assert_series_equal(
            fast["padj"], exact["padj"], rtol=1e-6, atol=1e-12
        )


class TestSignalingPatternsRecovered:
    """M26: a planted two-pattern signal is recovered (test_basic cannot fail)."""

    @staticmethod
    def _planted_adata(seed=0):
        import anndata as ad
        from scipy.sparse import csr_matrix

        rng = np.random.default_rng(seed)
        # Regular grid like Visium: the neighbour aggregation sums (it is not
        # row-normalised), so uneven random density would dominate the signal
        gx, gy = np.meshgrid(np.arange(20) * 50.0, np.arange(20) * 50.0)
        x, y = gx.ravel(), gy.ravel()
        n = len(x)
        f_a, f_b = x / x.max(), y / y.max()  # two smooth spatial fields
        prot_a, prot_b = ["PA1", "PA2", "PA3"], ["PB1", "PB2", "PB3"]
        noise_p = [f"PN{i}" for i in range(4)]
        genes = prot_a + prot_b + noise_p + [f"G{i}" for i in range(40)]
        lam = np.full((n, len(genes)), 5.0)
        for j, g in enumerate(genes):
            if g in prot_a:
                lam[:, j] = 2 + 40 * f_a
            elif g in prot_b:
                lam[:, j] = 2 + 40 * f_b
        X = rng.poisson(lam).astype(float)
        spots = [f"s{i}" for i in range(n)]
        adata = ad.AnnData(
            X=csr_matrix(X),
            obs=pd.DataFrame({"coordinate_x_um": x, "coordinate_y_um": y}, index=spots),
            var=pd.DataFrame(index=genes),
        )
        proteins = prot_a + prot_b + noise_p
        z = np.vstack(
            [3 * f_a + rng.normal(0, 0.3, n) for _ in prot_a]
            + [3 * f_b + rng.normal(0, 0.3, n) for _ in prot_b]
            + [rng.normal(0, 1, n) for _ in noise_p]
        )
        zscore = pd.DataFrame(z, index=proteins, columns=spots)
        adata.uns["spacet"] = {
            "SecAct_output": {
                "SecretedProteinActivity": {"zscore": zscore, "pvalue": zscore.abs()}
            }
        }
        return adata, prot_a, prot_b

    def test_planted_patterns(self):
        adata, prot_a, prot_b = self._planted_adata()
        secact_signaling_patterns(adata, k=2, seed=0)
        W = adata.uns["spacet"]["SecAct_output"]["pattern"]["weight_W"]
        assert set(prot_a + prot_b) <= set(W.index)  # planted proteins kept
        top = W.idxmax(axis=1)
        assert top[prot_a].nunique() == 1 and top[prot_b].nunique() == 1
        assert top[prot_a].iloc[0] != top[prot_b].iloc[0]  # two distinct patterns


class TestVelocityUnchanged:
    """M7: velocity outputs pinned before the sparse rewrite."""

    def test_outputs_match_golden(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from _velocity_golden import compute

        golden = np.load(
            Path(__file__).resolve().parents[1] / "data" / "velocity_golden.npz"
        )
        got = compute()
        assert sorted(got) == sorted(k for k in golden.files if k != "base_commit")
        for key, val in got.items():
            assert val.shape == golden[key].shape, key
            assert len(val) > 0, key
            np.testing.assert_allclose(
                val, golden[key], rtol=1e-12, atol=0, err_msg=key
            )

    @skipno_gpu
    def test_gpu_matches_cpu(self):
        """The GPU branch of _build_weighted_matrix gives the CPU arrows."""
        import sys
        from pathlib import Path

        import spatialgpu as sp

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from _velocity_golden import velocity_adata

        out = {}
        try:
            for backend in ("cpu", "gpu"):
                sp.set_backend(backend)
                assert sp.get_backend().is_gpu_active == (backend == "gpu")
                out[backend] = secact_signaling_velocity(
                    velocity_adata(), gene="TGFB1", signal_mode="sending"
                )["arrows"]
        finally:
            sp.set_backend("auto")
        assert len(out["cpu"]) > 0
        pd.testing.assert_frame_equal(out["gpu"], out["cpu"], rtol=1e-12, atol=0)

    def test_no_dense_expression_or_weights(self, monkeypatch):
        """Velocity reads one gene row and keeps the n x n weights sparse."""
        import sys
        from pathlib import Path

        from scipy import sparse

        import spatialgpu.deconvolution.secact as secact

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from _velocity_golden import velocity_adata

        def refuse(*a, **k):
            raise AssertionError("densified the full expression matrix")

        monkeypatch.setattr(secact, "_get_expression_matrix", refuse)
        built = []
        orig = secact._build_weighted_matrix
        monkeypatch.setattr(
            secact,
            "_build_weighted_matrix",
            lambda *a, **k: built.append(orig(*a, **k)) or built[-1],
        )
        r = secact.secact_signaling_velocity(velocity_adata(), gene="TGFB1")
        assert len(r["arrows"]) > 0
        assert built and all(sparse.issparse(w) for w in built)
        r = secact.secact_signaling_velocity_scst(
            velocity_adata(), "A", "TGFB1", "B", "cell_type", radius=120
        )
        assert len(r["arrows"]) > 0


class TestSmallDefects:
    """L4: stale CCC filter and mislabelled velocity plots."""

    @staticmethod
    def _ccc_adata():
        adata = TestSignalingPatternsRecovered._planted_adata()[0]
        x = adata.obs["coordinate_x_um"]
        adata.obs["cell_type"] = np.where(x > np.median(x), "A", "B")
        return adata

    def test_ccc_filter_recomputed_for_new_radius(self):
        adata = self._ccc_adata()
        secact_spatial_ccc(adata, cell_type_col="cell_type", radius=200)
        secact_spatial_ccc(adata, cell_type_col="cell_type", radius=600)
        fresh = self._ccc_adata()
        secact_spatial_ccc(fresh, cell_type_col="cell_type", radius=600)
        out = adata.uns["spacet"]["SecAct_output"]
        ref = fresh.uns["spacet"]["SecAct_output"]
        pd.testing.assert_frame_equal(out["ccc_SP"], ref["ccc_SP"])
        pd.testing.assert_frame_equal(
            out["SecretedProteinCCC"], ref["SecretedProteinCCC"]
        )

    def test_ccc_filter_reused_for_same_inputs(self):
        """As R: a second call with the same radius/spots reuses ccc_SP."""
        adata = self._ccc_adata()
        secact_spatial_ccc(adata, cell_type_col="cell_type", radius=200)
        out = adata.uns["spacet"]["SecAct_output"]
        assert len(out["SecretedProteinCCC"]) > 0
        # Mark every stored protein as failing the filter: reuse => no CCC rows
        out["ccc_SP"] = out["ccc_SP"].assign(r=-1.0)
        secact_spatial_ccc(adata, cell_type_col="cell_type", radius=200)
        assert len(adata.uns["spacet"]["SecAct_output"]["SecretedProteinCCC"]) == 0

    def test_ccc_filter_without_key_recomputed(self):
        """A ccc_SP with no record of its inputs cannot be trusted."""
        adata = self._ccc_adata()
        fresh = self._ccc_adata()
        secact_spatial_ccc(fresh, cell_type_col="cell_type", radius=200)
        ref = fresh.uns["spacet"]["SecAct_output"]
        out = adata.uns["spacet"].setdefault("SecAct_output", {})
        out["ccc_SP"] = ref["ccc_SP"].assign(r=-1.0)
        secact_spatial_ccc(adata, cell_type_col="cell_type", radius=200)
        pd.testing.assert_frame_equal(
            adata.uns["spacet"]["SecAct_output"]["ccc_SP"], ref["ccc_SP"]
        )

    def test_velocity_plot_warns_on_mode_mismatch(self, mock_adata_secact):
        secact_signaling_velocity(
            mock_adata_secact, gene="TGFB1", signal_mode="sending"
        )
        with pytest.warns(UserWarning, match="computed with signal_mode='sending'"):
            fig = visualize_secact_velocity(
                mock_adata_secact, gene="TGFB1", signal_mode="receiving", dpi=50
            )
        plt.close(fig)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            fig = visualize_secact_velocity(
                mock_adata_secact, gene="TGFB1", signal_mode="sending", dpi=50
            )
        plt.close(fig)
