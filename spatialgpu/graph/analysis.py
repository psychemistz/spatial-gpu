"""
GPU-accelerated spatial graph analysis functions.

Provides neighborhood enrichment, co-occurrence, and interaction analysis
with significant speedups on GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from tqdm import tqdm

if TYPE_CHECKING:
    import anndata as ad
    from numpy.typing import NDArray


def nhood_enrichment(
    adata: ad.AnnData,
    cluster_key: str,
    connectivity_key: str = "spatial_connectivities",
    n_perms: int = 1000,
    seed: int | None = None,
    copy: bool = False,
    show_progress: bool = True,
) -> tuple[NDArray, NDArray] | None:
    """
    Compute neighborhood enrichment with GPU acceleration.

    This is a drop-in replacement for `squidpy.gr.nhood_enrichment` with
    significant speedup on GPU.

    Parameters
    ----------
    adata
        Annotated data object with spatial graph.
    cluster_key
        Key in `adata.obs` containing cluster labels.
    connectivity_key
        Key in `adata.obsp` containing connectivity matrix.
    n_perms
        Number of permutations for statistical testing.
    seed
        Random seed for reproducibility.
    copy
        Return results instead of storing in adata.

    Returns
    -------
    If `copy=True`, returns (zscore, count) arrays.
    Otherwise stores results in `adata.uns[f'{cluster_key}_nhood_enrichment']`.

    Examples
    --------
    >>> import spatialgpu as sp
    >>> sp.graph.spatial_neighbors(adata, n_neighbors=6)
    >>> zscore, count = sp.graph.nhood_enrichment(
    ...     adata, cluster_key="cell_type", copy=True
    ... )
    """
    from spatialgpu.core.backend import get_backend

    backend = get_backend()

    # Get cluster labels
    from spatialgpu.graph.utils import get_cluster_codes

    categories, cluster_idx = get_cluster_codes(adata, cluster_key)

    n_clusters = len(categories)

    # Canonical CSR: the GPU kernel reads indptr/indices as rows, so CSC input
    # would be transposed; explicitly stored zeros are not edges (the CPU path
    # skips them via nonzero()).
    adj = sparse.csr_matrix(adata.obsp[connectivity_key])
    adj.sum_duplicates()
    adj.eliminate_zeros()

    if backend.is_gpu_active:
        zscore, count = _nhood_enrichment_gpu(
            adj, cluster_idx, n_clusters, n_perms, seed, show_progress
        )
    else:
        zscore, count = _nhood_enrichment_cpu(
            adj, cluster_idx, n_clusters, n_perms, seed, show_progress
        )

    if copy:
        return zscore, count

    # Store in adata
    adata.uns[f"{cluster_key}_nhood_enrichment"] = {
        "zscore": zscore,
        "count": count,
        "categories": categories,
    }
    return None


def _nhood_enrichment_gpu(
    adj: sparse.csr_matrix,
    cluster_idx: NDArray,
    n_clusters: int,
    n_perms: int,
    seed: int | None,
    show_progress: bool,
) -> tuple[NDArray, NDArray]:
    """GPU implementation of neighborhood enrichment."""
    from spatialgpu.core.array_utils import to_cpu, to_gpu
    from spatialgpu.core.backend import get_backend

    get_backend()
    import cupy as cp

    # Local generator: a seed must not reset CuPy's process-wide stream
    rng = cp.random.RandomState(seed) if seed is not None else cp.random

    # Transfer to GPU
    cluster_idx_gpu = to_gpu(cluster_idx.astype(np.int32))

    # Convert sparse matrix to GPU
    adj_indices = to_gpu(adj.indices.astype(np.int32))
    adj_indptr = to_gpu(adj.indptr.astype(np.int32))

    # Compute observed counts
    count = _compute_interaction_count_gpu(
        adj_indices, adj_indptr, cluster_idx_gpu, n_clusters
    )
    count = to_cpu(count)

    # Permutation test
    perm_counts = cp.zeros((n_perms, n_clusters, n_clusters), dtype=cp.float64)

    iterator = range(n_perms)
    if show_progress:
        iterator = tqdm(iterator, desc="Permutation test")

    for i in iterator:
        # Permute cluster labels
        perm_idx = rng.permutation(cluster_idx_gpu)
        perm_count = _compute_interaction_count_gpu(
            adj_indices, adj_indptr, perm_idx, n_clusters
        )
        perm_counts[i] = perm_count

    # Compute z-scores
    perm_mean = to_cpu(cp.mean(perm_counts, axis=0))
    perm_std = to_cpu(cp.std(perm_counts, axis=0))

    # Avoid division by zero
    perm_std[perm_std == 0] = 1

    zscore = (count - perm_mean) / perm_std

    return zscore, count


def _compute_interaction_count_gpu(
    adj_indices,
    adj_indptr,
    cluster_idx,
    n_clusters: int,
):
    """Compute interaction count matrix on GPU using custom kernel."""
    import cupy as cp

    n_cells = len(cluster_idx)
    # 64-bit integer counts: float32 stops incrementing at 2^24 (~16.7M edges)
    count = cp.zeros((n_clusters, n_clusters), dtype=cp.uint64)

    # CUDA kernel for counting interactions
    interaction_kernel = cp.ElementwiseKernel(
        "raw int32 adj_indices, raw int32 adj_indptr, raw int32 cluster_idx, int32 n_clusters",
        "raw uint64 count",
        """
        int cell_i = i;
        int cluster_i = cluster_idx[cell_i];
        int start = adj_indptr[cell_i];
        int end = adj_indptr[cell_i + 1];

        for (int j = start; j < end; j++) {
            int cell_j = adj_indices[j];
            int cluster_j = cluster_idx[cell_j];
            atomicAdd(&count[cluster_i * n_clusters + cluster_j], 1ULL);
        }
        """,
        "interaction_kernel",
    )

    interaction_kernel(
        adj_indices, adj_indptr, cluster_idx, n_clusters, count, size=n_cells
    )

    return count


def _nhood_enrichment_cpu(
    adj: sparse.csr_matrix,
    cluster_idx: NDArray,
    n_clusters: int,
    n_perms: int,
    seed: int | None,
    show_progress: bool,
) -> tuple[NDArray, NDArray]:
    """CPU implementation of neighborhood enrichment."""
    # Local generator: a seed must not reset NumPy's process-wide stream
    rng = np.random.RandomState(seed) if seed is not None else np.random

    # Compute observed counts
    count = _compute_interaction_count_cpu(adj, cluster_idx, n_clusters)

    # Permutation test
    perm_counts = np.zeros((n_perms, n_clusters, n_clusters), dtype=np.float64)

    iterator = range(n_perms)
    if show_progress:
        iterator = tqdm(iterator, desc="Permutation test")

    for i in iterator:
        perm_idx = rng.permutation(cluster_idx)
        perm_counts[i] = _compute_interaction_count_cpu(adj, perm_idx, n_clusters)

    # Compute z-scores
    perm_mean = np.mean(perm_counts, axis=0)
    perm_std = np.std(perm_counts, axis=0)
    perm_std[perm_std == 0] = 1

    zscore = (count - perm_mean) / perm_std

    return zscore, count


def _compute_interaction_count_cpu(
    adj: sparse.csr_matrix,
    cluster_idx: NDArray,
    n_clusters: int,
) -> NDArray:
    """Compute interaction count matrix on CPU."""
    # 64-bit integer counts: float32 stops incrementing at 2^24 (~16.7M edges)
    count = np.zeros((n_clusters, n_clusters), dtype=np.int64)

    rows, cols = adj.nonzero()
    cluster_rows = cluster_idx[rows]
    cluster_cols = cluster_idx[cols]
    np.add.at(count, (cluster_rows, cluster_cols), 1)

    return count


def co_occurrence(
    adata: ad.AnnData,
    cluster_key: str,
    spatial_key: str = "spatial",
    interval: int | Sequence[float] | None = None,
    n_splits: int | None = None,
    copy: bool = False,
    show_progress: bool = True,
) -> tuple[NDArray, NDArray] | None:
    """
    Compute spatial co-occurrence with GPU acceleration.

    Same definition as `squidpy.gr.co_occurrence`: for each distance
    threshold ``t`` (cumulative, ``d <= t``) and clusters ``a``, ``b``, the
    score is ``P(a | b within t) / P(a)`` over ordered pairs of distinct
    cells.

    Parameters
    ----------
    adata
        Annotated data object with spatial coordinates.
    cluster_key
        Key in `adata.obs` containing cluster labels.
    spatial_key
        Key in `adata.obsm` containing spatial coordinates.
    interval
        Distance thresholds (sorted; the first is only the lower edge, as in
        squidpy), or an int number of thresholds spanning squidpy's default
        range. Default: 50 thresholds, as squidpy.
    n_splits
        Number of distance bins when ``interval`` is not given
        (``n_splits + 1`` thresholds over squidpy's default range).
    copy
        Return results instead of storing in adata.

    Returns
    -------
    If `copy=True`, returns ``(occ, interval)``: ``occ`` has shape
    ``(n_clusters, n_clusters, len(interval) - 1)``.
    Otherwise stores ``{"occ", "interval", "categories"}`` in
    `adata.uns[f'{cluster_key}_co_occurrence']`.

    Examples
    --------
    >>> import spatialgpu as sp
    >>> occurrence, intervals = sp.graph.co_occurrence(
    ...     adata, cluster_key="cell_type", copy=True
    ... )
    """
    from spatialgpu.core.backend import get_backend
    from spatialgpu.graph.utils import get_cluster_codes, get_spatial_coords

    coords = np.asarray(get_spatial_coords(adata, spatial_key=spatial_key))
    categories, cluster_idx = get_cluster_codes(adata, cluster_key)
    n_clusters = len(categories)

    if interval is None:
        interval = 50 if n_splits is None else n_splits + 1
    if isinstance(interval, (int, np.integer)):
        t_min, t_max = _co_occurrence_default_range(coords)
        interval = np.linspace(t_min, t_max, num=int(interval))
    else:
        interval = np.sort(np.asarray(interval, dtype=np.float64))
    if len(interval) < 2:
        raise ValueError(f"interval needs >= 2 thresholds, got {len(interval)}.")

    if get_backend().is_gpu_active:
        import cupy as xp
    else:
        xp = np
    counts = _co_occurrence_counts(
        coords, cluster_idx, n_clusters, interval[1:], xp, show_progress
    )
    occurrence = _co_occurrence_ratio(counts)

    if copy:
        return occurrence, interval

    adata.uns[f"{cluster_key}_co_occurrence"] = {
        "occ": occurrence,
        "interval": interval,
        "categories": categories,
    }
    return None


def _co_occurrence_default_range(coords: NDArray) -> tuple[float, float]:
    """squidpy's ``_find_min_max``: threshold range from coordinate sums."""
    coord_sum = coords.sum(axis=1)
    min_idx, min_idx2 = np.argpartition(coord_sum, 2)[:2]
    max_idx = np.argmax(coord_sum)
    t_max = np.linalg.norm(coords[min_idx] - coords[max_idx]) / 2.0
    t_min = np.linalg.norm(coords[min_idx] - coords[min_idx2])
    return float(t_min), float(t_max)


def _co_occurrence_counts(
    coords: NDArray,
    cluster_idx: NDArray,
    n_clusters: int,
    thresholds: NDArray,
    xp=np,
    show_progress: bool = False,
    max_elements: int = 50_000_000,
) -> NDArray:
    """Ordered pairs (i != j) of cluster (a, b) with distance <= each threshold.

    Returns float64 counts of shape (n_clusters, n_clusters, n_thresholds).
    Runs on NumPy or CuPy (``xp``); distances are float64. Rows are processed
    in chunks of ``max_elements // n_cells`` to bound memory.
    """
    n_cells = len(cluster_idx)
    chunk_size = max(1, max_elements // max(n_cells, 1))
    n_thr = len(thresholds)
    pts = xp.asarray(coords, dtype=xp.float64)
    onehot = xp.asarray(
        cluster_idx[:, None] == np.arange(n_clusters)[None, :], dtype=xp.float64
    )
    thr_sq = xp.asarray(np.asarray(thresholds, dtype=np.float64) ** 2)
    per_bin = xp.zeros((n_thr, n_clusters, n_clusters), dtype=xp.float64)

    starts = range(0, n_cells, chunk_size)
    if show_progress:
        starts = tqdm(list(starts), desc="Computing co-occurrence")
    for start in starts:
        end = min(start + chunk_size, n_cells)
        diff = pts[start:end, None, :] - pts[None, :, :]
        d2 = (diff * diff).sum(axis=2)
        d2[xp.arange(end - start), xp.arange(start, end)] = xp.inf  # i != j
        # First threshold each pair falls under; n_thr means "none"
        first = xp.searchsorted(thr_sq, d2, side="left")
        for r in range(n_thr):
            in_bin = (first == r).astype(xp.float64)
            per_bin[r] += onehot[start:end].T @ in_bin @ onehot

    counts = xp.cumsum(per_bin, axis=0).transpose(1, 2, 0)
    return counts.get() if xp is not np else counts


def _co_occurrence_ratio(counts: NDArray) -> NDArray:
    """squidpy's ``P(a | b) / P(a)`` from pair counts (k, k, n_thresholds)."""
    row_sums = counts.sum(axis=0)  # (k, n_thr): pairs with second label b
    totals = row_sums.sum(axis=0)  # (n_thr,)
    probs = np.divide(row_sums, totals, out=np.zeros_like(row_sums), where=totals > 0)
    cond = np.divide(
        counts,
        row_sums[:, None, :],
        out=np.zeros_like(counts),
        where=row_sums[:, None, :] > 0,
    )  # cond[c, i, r] = counts[c, i, r] / row_sums[c, r]
    occ = np.divide(
        cond.transpose(1, 0, 2),
        probs[:, None, :],
        out=np.zeros_like(counts),
        where=(probs[:, None, :] > 0) & (row_sums[None, :, :] > 0),
    )
    return occ


def interaction_matrix(
    adata: ad.AnnData,
    cluster_key: str,
    connectivity_key: str = "spatial_connectivities",
    normalized: bool = True,
    copy: bool = False,
) -> NDArray | None:
    """
    Compute cell-cell interaction matrix.

    Parameters
    ----------
    adata
        Annotated data object with spatial graph.
    cluster_key
        Key in `adata.obs` containing cluster labels.
    connectivity_key
        Key in `adata.obsp` containing connectivity matrix.
    normalized
        Normalize by expected frequencies.
    copy
        Return results instead of storing in adata.

    Returns
    -------
    If `copy=True`, returns interaction matrix.
    Otherwise stores in `adata.uns[f'{cluster_key}_interaction_matrix']`.
    """
    # Get cluster labels
    from spatialgpu.graph.utils import get_cluster_codes

    categories, cluster_idx = get_cluster_codes(adata, cluster_key)

    n_clusters = len(categories)

    # Get connectivity matrix
    adj = adata.obsp[connectivity_key]
    if not sparse.issparse(adj):
        adj = sparse.csr_matrix(adj)

    # Compute interaction counts
    interaction = _compute_interaction_count_cpu(adj, cluster_idx, n_clusters)

    if normalized:
        # Normalize by expected frequencies
        cluster_counts = np.bincount(cluster_idx, minlength=n_clusters)
        expected = np.outer(cluster_counts, cluster_counts) / len(cluster_idx)
        expected = np.maximum(expected, 1)
        interaction = interaction / expected

    if copy:
        return interaction

    adata.uns[f"{cluster_key}_interaction_matrix"] = {
        "interaction": interaction,
        "categories": categories,
    }
    return None


def centrality_scores(
    adata: ad.AnnData,
    cluster_key: str,
    connectivity_key: str = "spatial_connectivities",
    score_types: Sequence[str] = ("degree", "closeness", "betweenness"),
    copy: bool = False,
) -> dict[str, NDArray] | None:
    """
    Compute graph centrality scores per cluster.

    Parameters
    ----------
    adata
        Annotated data object with spatial graph.
    cluster_key
        Key in `adata.obs` containing cluster labels.
    connectivity_key
        Key in `adata.obsp` containing connectivity matrix.
    score_types
        Types of centrality scores to compute.
    copy
        Return results instead of storing in adata.

    Returns
    -------
    If `copy=True`, returns dict of score arrays.
    Otherwise stores in `adata.uns[f'{cluster_key}_centrality_scores']`.
    """
    import networkx as nx

    from spatialgpu.core.backend import get_backend

    get_backend()

    adj = adata.obsp[connectivity_key]

    # Get cluster labels
    from spatialgpu.graph.utils import get_cluster_codes

    categories, cluster_idx = get_cluster_codes(adata, cluster_key)

    n_clusters = len(categories)
    n_cells = len(cluster_idx)

    # Build networkx graph
    G = nx.from_scipy_sparse_array(adj)

    scores = {}

    # Pre-compute cluster sums helper for vectorized mean-per-cluster
    cluster_counts = np.bincount(cluster_idx, minlength=n_clusters).astype(np.float64)
    cluster_counts = np.maximum(cluster_counts, 1)  # avoid div-by-zero

    if "degree" in score_types:
        degree = np.array([d for _, d in G.degree()], dtype=np.float64)
        sums = np.bincount(cluster_idx, weights=degree, minlength=n_clusters)
        scores["degree"] = sums / cluster_counts

    if "closeness" in score_types:
        closeness = np.fromiter(
            nx.closeness_centrality(G).values(), dtype=np.float64, count=n_cells
        )
        sums = np.bincount(cluster_idx, weights=closeness, minlength=n_clusters)
        scores["closeness"] = sums / cluster_counts

    if "betweenness" in score_types:
        k = min(1000, n_cells)
        # Above 1000 cells networkx samples k source nodes; a fixed seed keeps
        # the result reproducible (nx uses a local generator for it).
        betweenness = np.fromiter(
            nx.betweenness_centrality(G, k=k, seed=0).values(),
            dtype=np.float64,
            count=n_cells,
        )
        sums = np.bincount(cluster_idx, weights=betweenness, minlength=n_clusters)
        scores["betweenness"] = sums / cluster_counts

    if copy:
        return scores

    adata.uns[f"{cluster_key}_centrality_scores"] = {
        "scores": scores,
        "categories": categories,
    }
    return None
