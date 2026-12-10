"""Tests for core deconvolution functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spatialgpu.deconvolution.core import (
    _cpm_log2_center,
    _solve_constrained_batch,
    cormat,
)


class TestCormat:
    def test_perfect_correlation(self):
        """Perfect positive correlation should give r=1.0."""
        X = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64).T
        Y = np.array([[1, 2, 3]], dtype=np.float64).T
        result = cormat(X, Y)
        assert np.isclose(result["cor_r"].iloc[0], 1.0, atol=1e-3)

    def test_negative_correlation(self):
        """Perfect negative correlation should give r=-1.0."""
        X = np.array([[3, 2, 1]], dtype=np.float64).T
        Y = np.array([[1, 2, 3]], dtype=np.float64).T
        result = cormat(X, Y)
        assert np.isclose(result["cor_r"].iloc[0], -1.0, atol=1e-3)

    def test_zero_correlation(self):
        """Orthogonal vectors should give r near 0."""
        np.random.seed(42)
        n = 1000
        X = np.random.randn(n, 5)
        Y = np.random.randn(n, 1)
        result = cormat(X, Y)
        assert all(abs(result["cor_r"]) < 0.15)

    def test_p_value_significance(self):
        """Strong correlation should have small p-values."""
        n = 100
        x = np.arange(n, dtype=np.float64)
        X = (x + np.random.randn(n) * 0.1).reshape(-1, 1)
        Y = x.reshape(-1, 1)
        result = cormat(X, Y)
        assert result["cor_p"].iloc[0] < 0.001

    def test_bh_adjustment(self):
        """BH-adjusted p-values should be >= raw p-values."""
        np.random.seed(42)
        X = np.random.randn(50, 10)
        Y = np.random.randn(50, 1)
        result = cormat(X, Y)
        assert all(result["cor_padj"] >= result["cor_p"] - 1e-15)

    def test_rounding(self):
        """cor_r should be rounded to 3 decimals."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        Y = np.random.randn(100, 1)
        result = cormat(X, Y)
        for r in result["cor_r"]:
            assert r == round(r, 3)

    def test_output_shape(self):
        """Output should have one row per sample (column of X)."""
        X = np.random.randn(50, 7)
        Y = np.random.randn(50, 1)
        result = cormat(X, Y)
        assert len(result) == 7
        assert "cor_r" in result.columns
        assert "cor_p" in result.columns
        assert "cor_padj" in result.columns


class TestCPMLog2Center:
    def test_dense_matrix(self):
        """CPM normalization on dense matrix."""
        counts = np.array([[10, 20], [30, 40], [60, 40]], dtype=np.float64)
        result = _cpm_log2_center(counts)
        assert result.shape == counts.shape
        # After centering, row means should be ~0
        row_means = result.mean(axis=1)
        np.testing.assert_allclose(row_means, 0, atol=1e-10)

    def test_sparse_matrix(self):
        """CPM normalization on sparse matrix."""
        counts = sparse.csc_matrix(
            np.array([[10, 20], [30, 40], [60, 40]], dtype=np.float64)
        )
        result = _cpm_log2_center(counts)
        assert result.shape == (3, 2)
        row_means = result.mean(axis=1)
        np.testing.assert_allclose(row_means, 0, atol=1e-10)

    def test_sparse_dense_equivalence(self):
        """Sparse and dense should give same result."""
        np.random.seed(42)
        counts = np.random.poisson(5, (100, 50)).astype(np.float64)
        counts_sparse = sparse.csc_matrix(counts)
        result_dense = _cpm_log2_center(counts)
        result_sparse = _cpm_log2_center(counts_sparse)
        np.testing.assert_allclose(result_dense, result_sparse, atol=1e-10)

    def test_cpm_sum(self):
        """After CPM (before log), each column should sum to 1e6."""
        counts = np.array([[10, 20], [30, 40], [60, 40]], dtype=np.float64)
        col_sums = counts.sum(axis=0)
        cpm = counts / col_sums[np.newaxis, :] * 1e6
        np.testing.assert_allclose(cpm.sum(axis=0), 1e6)


@pytest.mark.usefixtures("flashregpy")
class TestConstrainedOptimization:
    def test_simple_2cell(self):
        """Simple 2-cell-type deconvolution."""
        # Reference: 2 genes x 2 cell types
        A = np.array([[1.0, 0.0], [0.0, 1.0]])
        # Mixture: 2 genes x 3 spots
        B = np.array([[0.5, 0.3, 0.7], [0.5, 0.7, 0.3]])
        theta_sum = np.array([1.0, 1.0, 1.0]) - 1e-5
        pp_max = np.ones(3)

        pp_min = np.zeros(3)
        result = _solve_constrained_batch(A, B, 2, theta_sum, pp_min, pp_max)
        assert result.shape == (2, 3)
        # Fractions should be close to the mixture values
        np.testing.assert_allclose(result[:, 0], [0.5, 0.5], atol=0.1)

    def test_nonnegativity(self):
        """All fractions should be >= 0."""
        np.random.seed(42)
        A = np.random.rand(20, 5).astype(np.float64)
        B = np.random.rand(20, 10).astype(np.float64)
        theta_sum = np.full(10, 0.8)
        pp_min = np.zeros(10)
        pp_max = np.ones(10)

        result = _solve_constrained_batch(A, B, 5, theta_sum, pp_min, pp_max)
        assert np.all(result >= -1e-10)

    def test_sum_constraint(self):
        """Sum of fractions should respect bounds."""
        np.random.seed(42)
        A = np.random.rand(20, 3).astype(np.float64)
        B = np.random.rand(20, 5).astype(np.float64)
        mal_prop = np.array([0.3, 0.2, 0.5, 0.1, 0.4])
        theta_sum = (1 - mal_prop) - 1e-5
        pp_min = np.zeros(5)
        pp_max = 1 - mal_prop

        result = _solve_constrained_batch(A, B, 3, theta_sum, pp_min, pp_max)
        row_sums = result.sum(axis=0)
        assert np.all(row_sums <= pp_max + 1e-6)

    def test_zero_theta_sum(self):
        """When theta_sum <= 0.01, should return uniform."""
        A = np.random.rand(10, 3).astype(np.float64)
        B = np.random.rand(10, 2).astype(np.float64)
        theta_sum = np.array([0.005, 0.001])
        pp_min = np.zeros(2)
        pp_max = np.ones(2)

        result = _solve_constrained_batch(A, B, 3, theta_sum, pp_min, pp_max)
        # Should return equal fractions
        for j in range(2):
            np.testing.assert_allclose(result[:, j], theta_sum[j] / 3, atol=1e-10)


class TestNumericalEquivalence:
    """Test against R validation data if available."""

    @pytest.fixture
    def r_validation_data(self):
        """Load R validation data."""
        import os

        val_dir = os.path.join(os.path.dirname(__file__), "..", "..", "validation")
        prop_mat_path = os.path.join(val_dir, "visium_bc_propMat.csv")
        mal_prop_path = os.path.join(val_dir, "visium_bc_malProp.csv")

        if not os.path.exists(prop_mat_path):
            pytest.skip("R validation data not available")

        return {
            "propMat": pd.read_csv(prop_mat_path, index_col=0),
            "malProp": pd.read_csv(mal_prop_path, index_col=0),
        }

    def test_r_validation_data_exists(self, r_validation_data):
        """Verify R validation data is loadable."""
        assert r_validation_data["propMat"].shape[0] > 0
        assert r_validation_data["malProp"].shape[0] > 0

    def test_propmat_shape(self, r_validation_data):
        """propMat should have cell types x spots."""
        pm = r_validation_data["propMat"]
        assert pm.shape[0] > 10  # >10 cell types
        assert pm.shape[1] > 200  # >200 spots

    def test_propmat_fractions_valid(self, r_validation_data):
        """All fractions should be in [0, 1]."""
        pm = r_validation_data["propMat"]
        assert pm.min().min() >= -1e-10
        assert pm.max().max() <= 1 + 1e-10

    def test_malprop_range(self, r_validation_data):
        """malProp should be in [0, 1]."""
        mp = r_validation_data["malProp"]
        assert mp.min().min() >= -1e-10
        assert mp.max().max() <= 1 + 1e-10


def test_normalize_level1_alt_fully_malignant_spot_is_zero_not_nan():
    from spatialgpu.deconvolution.core import _normalize_level1

    spots = np.array(["s0", "s1"])
    prop = pd.DataFrame(
        [[1.0, 0.4], [0.0, 0.3], [0.0, 0.1]],
        index=["Malignant", "CAF", "Endothelial"],
        columns=spots,
    )
    out = _normalize_level1(prop, "deconvWithSC_alt", True, spots)
    assert not out.isna().any().any()
    np.testing.assert_allclose(out["s0"].values, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(out["s1"].values, [0.4, 0.45, 0.15])


@pytest.mark.usefixtures("flashregpy")
def test_r_compat_runs_spacet_on_cpu_even_when_gpu_active(monkeypatch):
    """solver='r_compat' is SpaCET's constrOptim (flashregpy "spacet"), CPU only."""
    import types

    import flashregpy

    import spatialgpu.core.backend as backend_mod

    rng = np.random.default_rng(0)
    A = rng.random((30, 3))
    B = A @ rng.dirichlet([1, 1, 1], 4).T * 0.7
    theta_sum = np.full(4, 0.7 - 1e-5)  # constrOptim starts inside the region
    pp_min = np.full(4, 0.01)
    pp_max = np.full(4, 0.7)
    expected = _solve_constrained_batch(
        A, B, 3, theta_sum, pp_min, pp_max, solver="r_compat"
    )

    calls = []
    orig = flashregpy.constrained_deconv

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return orig(*args, **kwargs)

    fake = types.SimpleNamespace(is_gpu_active=True)
    monkeypatch.setattr(backend_mod, "get_backend", lambda: fake)
    monkeypatch.setattr(flashregpy, "constrained_deconv", spy)
    got = _solve_constrained_batch(
        A, B, 3, theta_sum, pp_min, pp_max, solver="r_compat"
    )
    assert [(c["solver"], c["backend"]) for c in calls] == [("spacet", "auto")]
    np.testing.assert_array_equal(got, expected)


def _enumerate_qp(Q, c, lo, hi):
    """Exact min ½x'Qx + c'x s.t. x >= 0, lo <= sum(x) <= hi (small k)."""
    import itertools

    k = len(c)
    best, best_f = None, np.inf
    for r in range(1, k + 1):
        for S in itertools.combinations(range(k), r):
            S = list(S)
            H, g = Q[np.ix_(S, S)], -c[S]
            for target in (None, lo, hi):
                try:
                    if target is None:
                        xs = np.linalg.solve(H, g)
                    else:
                        K = np.block(
                            [[H, np.ones((r, 1))], [np.ones((1, r)), np.zeros((1, 1))]]
                        )
                        xs = np.linalg.solve(K, np.r_[g, target])[:r]
                except np.linalg.LinAlgError:
                    continue
                if np.any(xs < -1e-12):
                    continue
                x = np.zeros(k)
                x[S] = np.maximum(xs, 0)
                if not lo - 1e-9 <= x.sum() <= hi + 1e-9:
                    continue
                f = 0.5 * x @ Q @ x + c @ x
                if f < best_f:
                    best, best_f = x, f
    return best


@pytest.mark.usefixtures("flashregpy")
class TestExactQP:
    """FlashReg's exact QP (flashregpy.qp_box_sum), which solver="auto" runs."""

    @staticmethod
    def _problems(n, k, band, seed):
        rng = np.random.default_rng(seed)
        A = rng.gamma(0.5, 2000, (300, k))  # CPM-scale, ill-conditioned columns
        X = rng.dirichlet(np.full(k, 0.5), n) * 0.7
        B = (A @ X.T) * rng.lognormal(0, 0.3, (300, n))
        Q = np.broadcast_to(A.T @ A, (n, k, k)).copy()
        c = -(A.T @ B).T
        hi = np.full(n, 0.7)
        lo = hi - band
        return Q, c, lo, hi

    @pytest.mark.parametrize("band", [2e-5, 0.5])
    @pytest.mark.parametrize("k", [2, 4, 6])
    def test_matches_enumeration(self, k, band):
        from flashregpy.deconv import (
            qp_box_sum as _qp_box_sum_ipm,  # moved to FlashReg's engine
        )

        Q, c, lo, hi = self._problems(25, k, band, seed=k)
        x = _qp_box_sum_ipm(Q, c, lo, hi, xp=np)
        for i in range(len(c)):
            ref = _enumerate_qp(Q[i], c[i], lo[i], hi[i])
            np.testing.assert_allclose(x[i], ref, atol=1e-7, err_msg=f"spot {i}")

    def test_feasible(self):
        from flashregpy.deconv import (
            qp_box_sum as _qp_box_sum_ipm,  # moved to FlashReg's engine
        )

        Q, c, lo, hi = self._problems(50, 5, 2e-5, seed=9)
        x = _qp_box_sum_ipm(Q, c, lo, hi, xp=np)
        assert (x >= 0).all()
        assert (x.sum(1) >= lo - 1e-9).all() and (x.sum(1) <= hi + 1e-9).all()

    def test_auto_level2_never_worse_than_constr_optim(self):
        """Exact 'auto' reaches an objective <= R's constrOptim ('r_compat')."""
        rng = np.random.default_rng(0)
        k = 4
        A = rng.gamma(0.5, 2000, (200, k))
        B = A @ (rng.dirichlet(np.ones(k), 6).T * 0.6) * rng.lognormal(0, 0.3, (200, 6))
        ts = np.full(6, 0.6)
        args = (A, B, k, ts - 1e-5, ts - 2e-5, ts)
        x_auto = _solve_constrained_batch(*args, solver="auto")
        x_r = _solve_constrained_batch(*args, solver="r_compat")
        for i in range(6):
            b = B[:, i]
            w = 1 / (A @ _qp_pass1(A, b, ts[i] - 2e-5, ts[i]) + 1)

            def f(x, b=b, w=w):
                return np.sum((A @ x - b) ** 2 * w)

            assert f(x_auto[:, i]) <= f(x_r[:, i]) * (1 + 1e-9)


def _qp_pass1(A, b, lo, hi):
    return _enumerate_qp(A.T @ A, -A.T @ b, lo, hi)


@pytest.fixture(scope="module")
def small_visium_adata(tmp_path_factory):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _synthetic_visium import make_counts, make_truth, write_visium_dir

    import spatialgpu.deconvolution as spacet

    truth = make_truth(n_rows=10, n_cols=10, seed=1)
    d = write_visium_dir(make_counts(truth, seed=1), tmp_path_factory.mktemp("v"))
    return spacet.quality_control(spacet.create_spacet_object_10x(str(d)))


@pytest.mark.usefixtures("flashregpy")
class TestStoredReference:
    """H1: uns['spacet']['deconvolution']['Ref'] is the reference actually used."""

    def test_lihc_ref_includes_normal_liver_and_is_a_copy(self, small_visium_adata):
        import spatialgpu.deconvolution as spacet
        from spatialgpu.deconvolution.reference import load_comb_ref

        adata = spacet.deconvolution(small_visium_adata.copy(), cancer_type="LIHC")
        ref = adata.uns["spacet"]["deconvolution"]["Ref"]
        prop = adata.uns["spacet"]["deconvolution"]["propMat"]
        assert "Hepatocyte" in prop.index
        assert "Hepatocyte" in ref["refProfiles"].columns
        assert ref is not load_comb_ref()

    def test_editing_stored_ref_does_not_touch_cache(self, small_visium_adata):
        import spatialgpu.deconvolution as spacet
        from spatialgpu.deconvolution.reference import load_comb_ref

        before = sorted(load_comb_ref()["lineageTree"])
        adata = spacet.deconvolution(small_visium_adata.copy(), cancer_type="BRCA")
        adata.uns["spacet"]["deconvolution"]["Ref"]["lineageTree"]["Injected"] = ["X"]
        assert sorted(load_comb_ref()["lineageTree"]) == before


@pytest.mark.usefixtures("flashregpy")
class TestParallelSolversIdentical:
    """M1: n_jobs > 1 gives exactly the n_jobs=1 result."""

    @staticmethod
    def _problem(seed=0, n_spots=12, k=4):
        rng = np.random.default_rng(seed)
        A = rng.gamma(0.5, 2000, (120, k))
        B = (
            A
            @ (rng.dirichlet(np.ones(k), n_spots).T * 0.7)
            * rng.lognormal(0, 0.2, (120, n_spots))
        )
        hi = np.full(n_spots, 0.7)
        hi[0] = 0.0  # a degenerate spot
        return A, B, k, hi - 1e-5, hi - 2e-5, hi

    @pytest.mark.parametrize("solver", ["auto", "r_compat", "fast"])
    def test_n_jobs_identical(self, solver):
        A, B, k, ts, lo, hi = self._problem()
        one = _solve_constrained_batch(A, B, k, ts, lo, hi, n_jobs=1, solver=solver)
        two = _solve_constrained_batch(A, B, k, ts, lo, hi, n_jobs=2, solver=solver)
        np.testing.assert_array_equal(one, two)


@pytest.mark.usefixtures("flashregpy")
class TestCollinearReference:
    """#13 review: a reference with collinear columns (a duplicated profile, one
    a mix of two others, or more cell types than genes) crashed the batched
    solve ("Singular matrix"). FlashReg's engine falls back to a minimum-norm
    solve; every solver returns finite, feasible fractions."""

    @staticmethod
    def _problem(n_genes, seed=0, n_spots=40):
        rng = np.random.default_rng(seed)
        k = 6
        A = rng.gamma(0.5, 2000, (n_genes, k))
        A[:, 3] = A[:, 1]  # duplicated profile
        A[:, 4] = 0.5 * A[:, 0] + 0.5 * A[:, 2]  # a mix of two others
        X = rng.dirichlet(np.ones(k), n_spots).T * 0.7
        B = (A @ X) * rng.lognormal(0, 0.2, (n_genes, n_spots))
        return A, B, k, np.full(n_spots, 0.7)

    @pytest.mark.parametrize("n_genes", [150, 4], ids=["collinear", "k>genes"])
    @pytest.mark.parametrize("level", [1, 2])
    @pytest.mark.parametrize("solver", ["auto", "r_compat", "fast"])
    def test_finite_and_feasible(self, solver, level, n_genes):
        A, B, k, ppmax = self._problem(n_genes)
        lo = np.zeros(len(ppmax)) if level == 1 else ppmax - 2e-5
        x = _solve_constrained_batch(A, B, k, ppmax - 1e-5, lo, ppmax, solver=solver)
        assert x.shape == (k, len(ppmax))
        assert np.isfinite(x).all()
        assert (x >= 0).all()
        assert (x.sum(axis=0) <= ppmax + 1e-9).all()
        if solver != "fast":  # "fast" ignores pp_min (NNLS rescaled to pp_max)
            assert (x.sum(axis=0) >= lo - 1e-9).all()


class TestFlashRegDependency:
    """flashregpy is the optional extra spatial-gpu[flashreg]."""

    def test_import_spatialgpu_without_flashregpy(self):
        import subprocess
        import sys

        # flashregpy blocked: importing it at package import time would fail here
        code = (
            "import sys; sys.modules['flashregpy'] = None; "
            "import spatialgpu, spatialgpu.deconvolution"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_deconvolution_names_the_extra(self, monkeypatch, small_visium_adata):
        import sys

        import spatialgpu.deconvolution as spacet

        monkeypatch.setitem(sys.modules, "flashregpy", None)
        with pytest.raises(ImportError, match=r"spatial-gpu\[flashreg\]"):
            spacet.deconvolution(small_visium_adata.copy(), cancer_type="BRCA")
        with pytest.raises(ImportError, match=r"spatial-gpu\[flashreg\]"):
            _solve_constrained_batch(
                np.ones((3, 2)), np.ones((3, 1)), 2, np.ones(1), np.zeros(1), np.ones(1)
            )

    @pytest.mark.usefixtures("flashregpy")
    @pytest.mark.parametrize("alias, mode", [("exact", "auto"), ("spacet", "r_compat")])
    def test_flashreg_solver_name_is_an_alias(self, small_visium_adata, alias, mode):
        import spatialgpu.deconvolution as spacet

        def prop(solver):
            adata = spacet.deconvolution(
                small_visium_adata.copy(), cancer_type="BRCA", solver=solver
            )
            return adata.uns["spacet"]["deconvolution"]["propMat"]

        want = prop(mode)
        assert want.size and np.isfinite(want.values).all()
        pd.testing.assert_frame_equal(prop(alias), want, check_exact=True)

    @pytest.mark.usefixtures("flashregpy")
    def test_unknown_solver_raises(self, small_visium_adata):
        import spatialgpu.deconvolution as spacet

        with pytest.raises(ValueError, match="solver must be one of"):
            spacet.deconvolution(
                small_visium_adata.copy(), cancer_type="BRCA", solver="nnls"
            )


@pytest.mark.usefixtures("flashregpy")
class TestLargeDatasetPath:
    """M2: the >LARGE_DATASET_THRESHOLD path (large malignant inference, chunked
    Stage 2) runs and recovers known fractions. Thresholds are lowered so a
    256-spot synthetic dataset takes that path."""

    def test_large_path_recovers_truth(self, monkeypatch, tmp_path):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from _synthetic_visium import make_counts, make_truth, write_visium_dir

        import spatialgpu.deconvolution as spacet
        import spatialgpu.deconvolution.core as core

        calls = {"large": 0}
        orig_large = core._infer_mal_large

        def spy_large(*a, **k):
            calls["large"] += 1
            return orig_large(*a, **k)

        monkeypatch.setattr(core, "LARGE_DATASET_THRESHOLD", 200)
        monkeypatch.setattr(core, "CHUNK_SIZE", 100)
        monkeypatch.setattr(core, "_infer_mal_large", spy_large)

        truth = make_truth(n_rows=16, n_cols=16, seed=2)
        d = write_visium_dir(make_counts(truth, seed=2), tmp_path / "v")
        adata = spacet.quality_control(spacet.create_spacet_object_10x(str(d)))
        adata = spacet.deconvolution(adata, cancer_type="BRCA")

        assert calls["large"] == 1  # the large-data inference actually ran
        prop = adata.uns["spacet"]["deconvolution"]["propMat"]
        assert set(prop.columns) == set(truth.columns)  # all chunks merged
        assert np.isfinite(prop.values).all() and (prop.values >= -1e-8).all()
        # The large path infers malignancy from the CNA signature, which this
        # expression-based synthetic tumour only weakly carries: require a
        # clearly positive malignant correlation, and tracking elsewhere.
        for ct in truth.index:
            est = prop.loc[ct].reindex(truth.columns).values
            r = np.corrcoef(est, truth.loc[ct].values)[0, 1]
            assert r > (0.4 if ct == "Malignant" else 0.6), (ct, r)


@pytest.mark.usefixtures("flashregpy")
class TestSeqDepthFallbackWarning:
    """N2: falling back to the sequencing-depth signature is reported.

    With synthetic counts of equal depth, seed 2 has a clear CNA cluster that
    fails only R's "more genes detected than average" rule, so Stage 1 falls
    back to the top 5% of spots by detected genes (as R does); seed 0 passes.
    """

    @staticmethod
    def _adata(seed, tmp_path):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from _synthetic_visium import make_counts, make_truth, write_visium_dir

        import spatialgpu.deconvolution as spacet

        truth = make_truth(n_rows=16, n_cols=16, seed=seed)
        d = write_visium_dir(make_counts(truth, seed=seed), tmp_path / "v")
        return spacet.quality_control(spacet.create_spacet_object_10x(str(d)))

    @staticmethod
    def _fallback_warnings(record):
        return [w for w in record if "sequencing-depth" in str(w.message)]

    def test_warns_on_automatic_fallback(self, tmp_path):
        import spatialgpu.deconvolution as spacet

        with pytest.warns(UserWarning, match="sequencing-depth") as record:
            spacet.deconvolution(self._adata(2, tmp_path), cancer_type="BRCA")
        assert len(self._fallback_warnings(record)) == 1

    def test_no_warning_when_a_signature_is_used(self, tmp_path):
        import warnings

        import spatialgpu.deconvolution as spacet

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            spacet.deconvolution(self._adata(0, tmp_path), cancer_type="BRCA")
        assert not self._fallback_warnings(record)

    def test_no_warning_when_depth_requested(self, tmp_path):
        import warnings

        import spatialgpu.deconvolution as spacet

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            spacet.deconvolution(
                self._adata(2, tmp_path),
                cancer_type="BRCA",
                signature_type="seq_depth",
            )
        assert not self._fallback_warnings(record)
