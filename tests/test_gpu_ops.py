"""CPU-vs-GPU equivalence tests for spatialgpu.core.gpu_ops primitives."""

import numpy as np
import pytest
from scipy.optimize import nnls as scipy_nnls
from scipy.spatial.distance import cdist as scipy_cdist
from scipy.stats import rankdata
from scipy.stats import spearmanr as scipy_spearmanr


def gpu_available():
    """Return True if a CUDA-capable GPU is accessible via CuPy."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


skipno_gpu = pytest.mark.skipif(not gpu_available(), reason="No GPU available")


class TestGPURankdata:
    """CPU-vs-GPU equivalence tests for gpu_rankdata."""

    @skipno_gpu
    def test_1d_average(self):
        """1-D array with ties: compare to scipy.stats.rankdata."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_rankdata

        data = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5], dtype=np.float64)
        expected = rankdata(data, method="average")

        result_gpu = gpu_rankdata(cp.asarray(data))
        result_cpu = cp.asnumpy(result_gpu)

        np.testing.assert_allclose(result_cpu, expected, atol=1e-6)

    @skipno_gpu
    def test_2d_columnwise(self):
        """2-D float32 array, axis=0: compare to np.apply_along_axis."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_rankdata

        rng = np.random.default_rng(42)
        data = rng.random((100, 20)).astype(np.float32)
        expected = np.apply_along_axis(
            lambda col: rankdata(col, method="average"), axis=0, arr=data
        )

        result_gpu = gpu_rankdata(cp.asarray(data), axis=0)
        result_cpu = cp.asnumpy(result_gpu)

        np.testing.assert_allclose(result_cpu, expected, atol=1e-5)

    @skipno_gpu
    def test_2d_rowwise(self):
        """2-D float32 array, axis=1: compare to np.apply_along_axis."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_rankdata

        rng = np.random.default_rng(42)
        data = rng.random((50, 200)).astype(np.float32)
        expected = np.apply_along_axis(
            lambda row: rankdata(row, method="average"), axis=1, arr=data
        )

        result_gpu = gpu_rankdata(cp.asarray(data), axis=1)
        result_cpu = cp.asnumpy(result_gpu)

        np.testing.assert_allclose(result_cpu, expected, atol=1e-5)

    @skipno_gpu
    def test_all_ties(self):
        """All identical values: average rank should be 2.5 for all."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_rankdata

        data = np.array([5, 5, 5, 5], dtype=np.float64)
        expected = np.full(4, 2.5)

        result_gpu = gpu_rankdata(cp.asarray(data))
        result_cpu = cp.asnumpy(result_gpu)

        np.testing.assert_allclose(result_cpu, expected, atol=1e-6)

    @skipno_gpu
    def test_no_ties(self):
        """No ties: average ranks equal ordinal ranks."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_rankdata

        data = np.array([10, 20, 30, 40, 50], dtype=np.float64)
        expected = rankdata(data, method="average")

        result_gpu = gpu_rankdata(cp.asarray(data))
        result_cpu = cp.asnumpy(result_gpu)

        np.testing.assert_allclose(result_cpu, expected, atol=1e-6)


class TestGPUSpearmanr:
    """CPU-vs-GPU equivalence tests for gpu_pairwise_spearmanr and gpu_cormat."""

    @skipno_gpu
    def test_pairwise_small(self):
        """Small (5, 30) matrix: compare rho and pval to scipy_spearmanr."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_pairwise_spearmanr

        rng = np.random.default_rng(42)
        mat_np = rng.random((5, 30)).astype(np.float64)

        rho_gpu, pval_gpu = gpu_pairwise_spearmanr(cp.asarray(mat_np))
        rho_cpu = cp.asnumpy(rho_gpu)
        pval_cpu = cp.asnumpy(pval_gpu)

        # Build reference from scipy: correlate each pair of rows
        n_vars = mat_np.shape[0]
        rho_ref = np.zeros((n_vars, n_vars))
        pval_ref = np.zeros((n_vars, n_vars))
        for i in range(n_vars):
            for j in range(n_vars):
                r, p = scipy_spearmanr(mat_np[i], mat_np[j])
                rho_ref[i, j] = r
                pval_ref[i, j] = p

        np.testing.assert_allclose(rho_cpu, rho_ref, atol=1e-6)
        np.testing.assert_allclose(pval_cpu, pval_ref, atol=1e-6)

    @skipno_gpu
    def test_pairwise_larger(self):
        """Larger (20, 500) matrix: compare rho atol=1e-5, pval atol=1e-4."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_pairwise_spearmanr

        rng = np.random.default_rng(123)
        mat_np = rng.random((20, 500)).astype(np.float64)

        rho_gpu, pval_gpu = gpu_pairwise_spearmanr(cp.asarray(mat_np))
        rho_cpu = cp.asnumpy(rho_gpu)
        pval_cpu = cp.asnumpy(pval_gpu)

        n_vars = mat_np.shape[0]
        rho_ref = np.zeros((n_vars, n_vars))
        pval_ref = np.zeros((n_vars, n_vars))
        for i in range(n_vars):
            for j in range(n_vars):
                r, p = scipy_spearmanr(mat_np[i], mat_np[j])
                rho_ref[i, j] = r
                pval_ref[i, j] = p

        np.testing.assert_allclose(rho_cpu, rho_ref, atol=1e-5)
        np.testing.assert_allclose(pval_cpu, pval_ref, atol=1e-4)

    @skipno_gpu
    def test_cormat_spearman(self):
        """gpu_cormat matches CPU cormat for (100, 50) X and (100, 1) Y."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_cormat
        from spatialgpu.deconvolution.core import cormat

        rng = np.random.default_rng(42)
        X_np = rng.random((100, 50)).astype(np.float64)
        Y_np = rng.random((100, 1)).astype(np.float64)

        # CPU reference
        ref_df = cormat(X_np, Y_np, method="spearman")
        ref_r = ref_df["cor_r"].to_numpy()
        ref_p = ref_df["cor_p"].to_numpy()

        # GPU
        rs_gpu, ps_gpu = gpu_cormat(
            cp.asarray(X_np), cp.asarray(Y_np), method="spearman"
        )
        rs_cpu = cp.asnumpy(rs_gpu)
        ps_cpu = cp.asnumpy(ps_gpu)

        np.testing.assert_allclose(rs_cpu, ref_r, atol=1e-3)
        np.testing.assert_allclose(ps_cpu, ref_p, atol=1e-3)

    @skipno_gpu
    def test_diagonal_is_one(self):
        """Diagonal of pairwise rho matrix must be exactly 1.0."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_pairwise_spearmanr

        rng = np.random.default_rng(42)
        mat_np = rng.random((10, 100)).astype(np.float64)

        rho_gpu, _ = gpu_pairwise_spearmanr(cp.asarray(mat_np))
        diag = cp.asnumpy(cp.diag(rho_gpu))

        np.testing.assert_array_equal(diag, np.ones(10))


class TestGPUNNLS:
    """CPU-vs-GPU equivalence tests for gpu_nnls and gpu_nnls_batch."""

    @skipno_gpu
    def test_basic_nnls(self):
        """Basic NNLS: non-negative true solution, compare to scipy nnls."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_nnls

        rng = np.random.default_rng(42)
        A_np = rng.random((50, 5)).astype(np.float64)
        x_true = np.abs(rng.standard_normal(5))
        b_np = A_np @ x_true + 0.1 * rng.standard_normal(50)

        x_ref, _ = scipy_nnls(A_np, b_np)
        x_gpu = gpu_nnls(cp.asarray(A_np), cp.asarray(b_np))
        x_cpu = cp.asnumpy(x_gpu)

        np.testing.assert_allclose(x_cpu, x_ref, atol=1e-5)

    @skipno_gpu
    def test_batch_nnls(self):
        """Batch NNLS: gpu_nnls_batch matches 20 individual scipy nnls calls."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_nnls_batch

        rng = np.random.default_rng(42)
        A_np = rng.random((50, 5)).astype(np.float64)
        B_np = np.abs(rng.standard_normal((50, 20)))

        X_ref = np.column_stack([scipy_nnls(A_np, B_np[:, j])[0] for j in range(20)])
        X_gpu = gpu_nnls_batch(cp.asarray(A_np), cp.asarray(B_np))
        X_cpu = cp.asnumpy(X_gpu)

        np.testing.assert_allclose(X_cpu, X_ref, atol=1e-5)

    @skipno_gpu
    def test_nnls_all_zero_rhs(self):
        """Zero right-hand side: solution should be all zeros."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_nnls

        A_np = np.eye(5, dtype=np.float64)
        b_np = np.zeros(5, dtype=np.float64)

        x_gpu = gpu_nnls(cp.asarray(A_np), cp.asarray(b_np))
        x_cpu = cp.asnumpy(x_gpu)

        np.testing.assert_array_equal(x_cpu, np.zeros(5))


class TestGPUNMF:
    """Tests for gpu_nmf: Non-negative Matrix Factorization on GPU."""

    @skipno_gpu
    def test_reconstruction(self):
        """Reconstruction error within 5% of the best possible rank-5 error."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_nmf

        rng = np.random.default_rng(42)
        V_np = np.abs(rng.standard_normal((50, 100)))
        V = cp.asarray(V_np)

        W, H = gpu_nmf(V, n_components=5, seed=42, max_iter=500)

        reconstruction = cp.asnumpy(W @ H)
        err = np.linalg.norm(V_np - reconstruction)
        rel_err = err / np.linalg.norm(V_np)

        # No rank-5 factorisation beats the truncated SVD (~0.53 for this V)
        s = np.linalg.svd(V_np, compute_uv=False)
        best = np.sqrt((s[5:] ** 2).sum()) / np.linalg.norm(V_np)
        assert (
            rel_err < 1.05 * best
        ), f"rel err {rel_err:.4f} vs rank-5 optimum {best:.4f}"

    @skipno_gpu
    def test_matches_sklearn(self):
        """GPU NMF reconstruction error should be within 1.5x of sklearn NMF."""
        import cupy as cp
        from sklearn.decomposition import NMF

        from spatialgpu.core.gpu_ops import gpu_nmf

        rng = np.random.default_rng(42)
        V_np = np.abs(rng.standard_normal((30, 80)))
        V = cp.asarray(V_np)

        # GPU NMF
        W_gpu, H_gpu = gpu_nmf(V, n_components=3, seed=42, max_iter=500)
        gpu_err = float(cp.linalg.norm(V - W_gpu @ H_gpu))

        # sklearn NMF reference
        model = NMF(n_components=3, random_state=42, max_iter=500)
        W_sk = model.fit_transform(V_np)
        H_sk = model.components_
        sk_err = np.linalg.norm(V_np - W_sk @ H_sk)

        assert (
            gpu_err <= 1.5 * sk_err
        ), f"GPU NMF error {gpu_err:.4f} is more than 1.5x sklearn error {sk_err:.4f}"

    @skipno_gpu
    def test_non_negative(self):
        """W and H must be non-negative after factorization."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_nmf

        rng = np.random.default_rng(7)
        V_np = np.abs(rng.standard_normal((40, 60)))
        V = cp.asarray(V_np)

        W, H = gpu_nmf(V, n_components=3, seed=7, max_iter=200)

        assert float(cp.min(W)) >= 0.0, "W contains negative values"
        assert float(cp.min(H)) >= 0.0, "H contains negative values"


class TestGPUCdist:
    """CPU-vs-GPU equivalence tests for gpu_cdist."""

    @skipno_gpu
    def test_euclidean(self):
        """Compare gpu_cdist to scipy.spatial.distance.cdist on float64 arrays."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_cdist

        rng = np.random.default_rng(42)
        A_np = rng.random((50, 2)).astype(np.float64)
        B_np = rng.random((30, 2)).astype(np.float64)

        ref = scipy_cdist(A_np, B_np, metric="euclidean")
        result = cp.asnumpy(gpu_cdist(cp.asarray(A_np), cp.asarray(B_np)))

        np.testing.assert_allclose(result, ref, atol=1e-6)

    @skipno_gpu
    def test_self_distance(self):
        """Self-distance matrix diagonal must be zero."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_cdist

        rng = np.random.default_rng(42)
        A_np = rng.random((20, 2)).astype(np.float64)

        result = cp.asnumpy(gpu_cdist(cp.asarray(A_np), cp.asarray(A_np)))
        diag = np.diag(result)

        np.testing.assert_allclose(diag, np.zeros(20), atol=1e-10)


class TestGPUBipartiteEdgeSwap:
    """Degree-preservation tests for gpu_bipartite_edge_swap."""

    @skipno_gpu
    def test_degree_preservation(self):
        """Row and column sums must be preserved after rewiring."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_bipartite_edge_swap

        rng = np.random.default_rng(42)
        mat_np = (rng.random((10, 8)) > 0.7).astype(np.int32)
        mat_gpu = cp.asarray(mat_np)

        row_sums_before = mat_np.sum(axis=1)
        col_sums_before = mat_np.sum(axis=0)

        rewired = gpu_bipartite_edge_swap(mat_gpu, seed=42)
        rewired_np = cp.asnumpy(rewired)

        np.testing.assert_array_equal(rewired_np.sum(axis=1), row_sums_before)
        np.testing.assert_array_equal(rewired_np.sum(axis=0), col_sums_before)

    @skipno_gpu
    def test_edge_count_preserved(self):
        """Total number of edges must be unchanged after rewiring."""
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_bipartite_edge_swap

        rng = np.random.default_rng(42)
        mat_np = (rng.random((15, 12)) > 0.6).astype(np.int32)
        mat_gpu = cp.asarray(mat_np)

        n_edges_before = int(mat_np.sum())

        rewired = gpu_bipartite_edge_swap(mat_gpu, seed=99)
        n_edges_after = int(cp.asnumpy(rewired).sum())

        assert (
            n_edges_after == n_edges_before
        ), f"Edge count changed: {n_edges_before} -> {n_edges_after}"


class TestBatchedEdgeSwapGPU:
    """bipartite_edge_swap_batch on CuPy (CPU behaviour is in test_interaction)."""

    @skipno_gpu
    def test_degrees_preserved_and_rewired_on_gpu(self):
        import cupy as cp

        from spatialgpu.core.gpu_ops import bipartite_edge_swap_batch

        rng = np.random.default_rng(0)
        mat = (rng.random((40, 50)) > 0.9).astype(np.int32)
        edges_l, perm_r = bipartite_edge_swap_batch(mat, n_perm=300, seed=1, xp=cp)
        assert isinstance(perm_r, np.ndarray) and perm_r.shape == (300, mat.sum())
        kept = []
        for p in range(300):
            m = np.zeros_like(mat)
            np.add.at(m, (edges_l, perm_r[p]), 1)
            assert m.max() == 1
            np.testing.assert_array_equal(m.sum(1), mat.sum(1))
            np.testing.assert_array_equal(m.sum(0), mat.sum(0))
            kept.append((m * mat).sum() / mat.sum())
        assert np.mean(kept) < 0.6


class TestGPUTrustConstr:
    """Tests for gpu_solve_qp and gpu_solve_qp_batch vs scipy trust-constr."""

    @skipno_gpu
    def test_matches_scipy_trust_constr(self):
        """Single QP: GPU projected gradient descent matches scipy trust-constr."""
        import cupy as cp
        from scipy.optimize import Bounds, LinearConstraint, minimize

        from spatialgpu.core.gpu_ops import gpu_solve_qp

        rng = np.random.default_rng(42)
        n_genes = 50
        n_cell = 5

        A = rng.standard_normal((n_genes, n_cell))
        x_true = np.abs(rng.standard_normal(n_cell)) * 0.2
        b = A @ x_true + 0.05 * rng.standard_normal(n_genes)

        AtA_np = A.T @ A
        Atb_np = A.T @ b
        ppmin = 0.1
        ppmax = 0.8

        # scipy trust-constr reference
        def f(x):
            return x @ AtA_np @ x - 2.0 * Atb_np @ x

        def jac(x):
            return 2.0 * AtA_np @ x - 2.0 * Atb_np

        def hess(x):
            return 2.0 * AtA_np

        theta0 = np.full(n_cell, ppmax / n_cell)
        ones = np.ones((1, n_cell))
        result = minimize(
            f,
            theta0,
            jac=jac,
            hess=hess,
            method="trust-constr",
            bounds=Bounds(0, np.inf),
            constraints=LinearConstraint(ones, ppmin, ppmax),
            options={"maxiter": 500, "gtol": 1e-15},
        )
        x_ref = result.x

        # GPU solution
        AtA_gpu = cp.asarray(AtA_np)
        Atb_gpu = cp.asarray(Atb_np)
        x_gpu = cp.asnumpy(gpu_solve_qp(AtA_gpu, Atb_gpu, n_cell, ppmin, ppmax))

        np.testing.assert_allclose(x_gpu, x_ref, atol=1e-4)

    @skipno_gpu
    def test_batch_qp(self):
        """Batch QP: gpu_solve_qp_batch matches scipy trust-constr per spot."""
        import cupy as cp
        from scipy.optimize import Bounds, LinearConstraint, minimize

        from spatialgpu.core.gpu_ops import gpu_solve_qp_batch

        rng = np.random.default_rng(42)
        n_genes = 30
        n_cell = 4
        n_spots = 10

        A = rng.standard_normal((n_genes, n_cell))
        AtA_np = A.T @ A
        B = np.abs(rng.standard_normal((n_genes, n_spots)))

        ppmin_np = np.full(n_spots, 0.1)
        ppmax_np = np.full(n_spots, 0.8)

        ones = np.ones((1, n_cell))

        # scipy reference per spot
        X_ref = np.empty((n_cell, n_spots))
        for i in range(n_spots):
            Atb_i = A.T @ B[:, i]

            def f(x, Atb=Atb_i):
                return x @ AtA_np @ x - 2.0 * Atb @ x

            def jac(x, Atb=Atb_i):
                return 2.0 * AtA_np @ x - 2.0 * Atb

            def hess(x):
                return 2.0 * AtA_np

            theta0 = np.full(n_cell, ppmax_np[i] / n_cell)
            result = minimize(
                f,
                theta0,
                jac=jac,
                hess=hess,
                method="trust-constr",
                bounds=Bounds(0, np.inf),
                constraints=LinearConstraint(ones, ppmin_np[i], ppmax_np[i]),
                options={"maxiter": 500, "gtol": 1e-15},
            )
            X_ref[:, i] = result.x

        # GPU batch solution
        A_gpu = cp.asarray(A)
        AtA_gpu = cp.asarray(AtA_np)
        B_gpu = cp.asarray(B)
        ppmin_gpu = cp.asarray(ppmin_np)
        ppmax_gpu = cp.asarray(ppmax_np)

        X_gpu = cp.asnumpy(
            gpu_solve_qp_batch(A_gpu, AtA_gpu, B_gpu, n_cell, ppmin_gpu, ppmax_gpu)
        )

        np.testing.assert_allclose(X_gpu, X_ref, atol=1e-3)


class TestCdistSelfDistance:
    """gpu_cdist zeroes rounding residue, not entries chosen by memory address.

    Array-module generic, so these also run on NumPy without a GPU.
    """

    def test_equal_arrays_in_separate_buffers_have_zero_diagonal(self):
        from spatialgpu.core.gpu_ops import gpu_cdist

        rng = np.random.default_rng(42)
        A = rng.random((200, 2)) * 1000
        d = gpu_cdist(A, A.copy())
        np.testing.assert_array_equal(np.diag(d), 0.0)

    def test_strided_view_sharing_memory_keeps_true_distances(self):
        from spatialgpu.core.gpu_ops import gpu_cdist

        X = np.arange(10, dtype=np.float64)[:, None] * np.array([[1.0, 0.0]])
        d = gpu_cdist(X[::2], X)  # same data pointer, different points
        np.testing.assert_allclose(d, scipy_cdist(X[::2], X), atol=1e-9)

    @skipno_gpu
    def test_matches_numpy_on_gpu(self):
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_cdist

        rng = np.random.default_rng(1)
        A = rng.random((300, 2)) * 1000
        d = cp.asnumpy(gpu_cdist(cp.asarray(A), cp.asarray(A.copy())))
        np.testing.assert_array_equal(np.diag(d), 0.0)
        np.testing.assert_allclose(d, scipy_cdist(A, A), atol=1e-6)


class TestCupySparseConversion:
    """M17: cupyx sparse matrices are GPU arrays and round-trip through to_cpu."""

    @skipno_gpu
    def test_round_trip(self):
        import cupyx.scipy.sparse as cp_sparse
        from scipy import sparse

        from spatialgpu.core.array_utils import is_gpu_array, to_cpu

        host = sparse.random(30, 20, density=0.2, format="csr", random_state=0)
        dev = cp_sparse.csr_matrix(host)
        assert is_gpu_array(dev)
        back = to_cpu(dev)
        assert sparse.issparse(back)
        np.testing.assert_array_equal(back.toarray(), host.toarray())
        assert to_cpu(dev, dtype=np.float32).dtype == np.float32

    def test_numpy_and_scipy_are_not_gpu(self):
        from scipy import sparse

        from spatialgpu.core.array_utils import is_gpu_array

        assert not is_gpu_array(np.zeros(3))
        assert not is_gpu_array(sparse.csr_matrix(np.eye(2)))
