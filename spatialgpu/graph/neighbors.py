"""
GPU-accelerated spatial neighbor graph construction.

Provides 10-100x speedup over Squidpy for large datasets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import sparse
from scipy.spatial import Delaunay

from spatialgpu.core._deprecation import warn_ignored

if TYPE_CHECKING:
    import anndata as ad
    from numpy.typing import NDArray


def spatial_neighbors(
    adata: ad.AnnData,
    n_neighbors: int = 6,
    radius: float | None = None,
    coord_type: Literal["grid", "generic"] = "generic",
    spatial_key: str = "spatial",
    key_added: str = "spatial",
    transform: Literal["spectral", "cosine", None] = None,
    n_rings: int = 1,
    percentile: float | None = None,
    set_diag: bool = False,
    copy: bool = False,
    symmetric: bool = False,
) -> ad.AnnData | None:
    """
    Build spatial neighbor graph with GPU acceleration.

    This is a drop-in replacement for `squidpy.gr.spatial_neighbors` with
    10-100x speedup on GPU for large datasets.

    Parameters
    ----------
    adata
        Annotated data object with spatial coordinates.
    n_neighbors
        Number of nearest neighbors for kNN graph. Ignored if `radius` is set.
    radius
        Radius for radius-based neighbor graph. If set, `n_neighbors` is ignored.
    coord_type
        Only "generic" is supported. squidpy's "grid" (hexagonal/square
        lattice neighbours) is not implemented and raises
        NotImplementedError.
    spatial_key
        Key in `adata.obsm` containing spatial coordinates.
    key_added
        Key to add to `adata.obsp` for connectivity and distances.
    transform
        Transformation to apply to distances:
        - "spectral": Spectral transformation
        - "cosine": Cosine similarity
        - None: No transformation
    n_rings
        Grid rings (squidpy, coord_type="grid" only). Not implemented: values
        other than 1 raise NotImplementedError.
    percentile
        If set, drop edges longer than this percentile of the graph's edge
        distances after building it (squidpy's definition; works with both
        the kNN and the radius graph).
    set_diag
        Whether to set diagonal elements to 1.
    symmetric
        kNN graph only. False (default): directed, each cell's
        ``n_neighbors`` nearest cells, as squidpy. True: union of both
        directions (symmetric adjacency; before 2026-12 this was the only
        behaviour). The radius graph is symmetric either way.
    copy
        Return a copy instead of modifying in place.

    Returns
    -------
    If `copy=True`, returns modified AnnData, otherwise modifies in place.

    Examples
    --------
    >>> import scanpy as sc
    >>> import spatialgpu as sp
    >>> adata = sc.datasets.visium_sge()
    >>> sp.graph.spatial_neighbors(adata, n_neighbors=6)
    >>> adata.obsp["spatial_connectivities"]
    <sparse matrix of shape (n_cells, n_cells)>
    """
    from spatialgpu.graph.utils import get_spatial_coords

    if copy:
        adata = adata.copy()

    if coord_type != "generic":
        raise NotImplementedError(
            f"coord_type={coord_type!r} is not implemented; only 'generic' "
            "(kNN or radius graph) is supported."
        )
    if n_rings != 1:
        raise NotImplementedError(
            "n_rings applies to squidpy's grid neighbours, which are not "
            "implemented (coord_type='generic' only)."
        )

    coords = get_spatial_coords(adata, spatial_key=spatial_key)

    # Build graph based on method
    if radius is not None:
        connectivities, distances = radius_graph(
            coords, radius=radius, set_diag=set_diag
        )
    else:
        connectivities, distances = knn_graph(
            coords, n_neighbors=n_neighbors, set_diag=set_diag, symmetric=symmetric
        )

    if percentile is not None:
        connectivities, distances = _prune_by_percentile(
            connectivities, distances, percentile
        )

    # Apply transformation if requested
    if transform == "spectral":
        connectivities = _spectral_transform(connectivities)
    elif transform == "cosine":
        connectivities = _cosine_transform(connectivities)

    # Store results
    adata.obsp[f"{key_added}_connectivities"] = connectivities
    adata.obsp[f"{key_added}_distances"] = distances

    # Store parameters in uns
    adata.uns[key_added] = {
        "connectivities_key": f"{key_added}_connectivities",
        "distances_key": f"{key_added}_distances",
        "params": {
            "n_neighbors": n_neighbors,
            "radius": radius,
            "coord_type": coord_type,
            "transform": transform,
            "symmetric": symmetric,
        },
    }

    if copy:
        return adata
    return None


def knn_graph(
    coords: NDArray,
    n_neighbors: int = 6,
    metric: str = "euclidean",
    set_diag: bool = False,
    return_distance: bool = True,
    symmetric: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """
    Build k-nearest neighbor graph with GPU acceleration.

    Parameters
    ----------
    coords
        Spatial coordinates, shape (n_cells, n_dims)
    n_neighbors
        Number of nearest neighbors
    metric
        Distance metric (currently only "euclidean" on GPU)
    set_diag
        Set diagonal to 1
    return_distance
        Deprecated and ignored; passing it warns.
        Also return distance matrix
    symmetric
        False (default): directed graph, row i holds its ``n_neighbors``
        nearest cells (squidpy's kNN graph). True: union of both directions,
        so a cell can have more than ``n_neighbors`` neighbours.

    Returns
    -------
    connectivities
        Binary connectivity matrix (sparse CSR)
    distances
        Distance matrix (sparse CSR)
    """
    warn_ignored("knn_graph", "return_distance", return_distance, True)
    from spatialgpu.core.backend import get_backend

    backend = get_backend()
    n_cells = coords.shape[0]

    # Ensure we don't request more neighbors than cells
    n_neighbors = min(n_neighbors, n_cells - 1)

    if backend.is_gpu_active:
        return _knn_graph_gpu(coords, n_neighbors, set_diag, symmetric)
    else:
        return _knn_graph_cpu(coords, n_neighbors, metric, set_diag, symmetric)


def _knn_graph_gpu(
    coords: NDArray,
    n_neighbors: int,
    set_diag: bool = False,
    symmetric: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """GPU implementation using cuML with CuPy brute-force fallback."""
    from spatialgpu.core.array_utils import to_cpu, to_gpu
    from spatialgpu.core.backend import get_backend

    backend = get_backend()

    n_cells = coords.shape[0]

    # Transfer to GPU. Center and keep float64: the ||a||^2 + ||b||^2 - 2ab
    # expansion in float32 loses whole units at Xenium/CosMx coordinate scales.
    coords_gpu = to_gpu(coords.astype(np.float64) - coords.mean(axis=0))

    try:
        cuml = backend.get_cuml()

        # Use cuML NearestNeighbors
        nn = cuml.neighbors.NearestNeighbors(
            n_neighbors=n_neighbors + 1,  # Include self
            metric="euclidean",
            algorithm="brute",  # Brute force is fast on GPU
        )
        nn.fit(coords_gpu)
        distances_arr, indices_arr = nn.kneighbors(coords_gpu)

        # Transfer back to CPU for sparse matrix construction
        distances_arr = to_cpu(distances_arr)
        indices_arr = to_cpu(indices_arr)
    except (ImportError, RuntimeError) as exc:
        # Fallback: CuPy brute-force kNN when cuML is unavailable
        import logging

        import cupy as cp

        logging.getLogger(__name__).warning(
            "cuML unavailable, falling back to CuPy brute-force kNN: %s", exc
        )

        k = n_neighbors + 1  # Include self
        chunk_size = min(5000, n_cells)
        all_distances = np.empty((n_cells, k), dtype=np.float64)
        all_indices = np.empty((n_cells, k), dtype=np.int64)

        # Pre-compute loop-invariant squared norms
        all_sq = cp.sum(coords_gpu**2, axis=1, keepdims=True).T

        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            chunk = coords_gpu[start:end]
            chunk_sq = cp.sum(chunk**2, axis=1, keepdims=True)
            dists_sq = chunk_sq + all_sq - 2.0 * chunk @ coords_gpu.T
            dists_sq = cp.maximum(dists_sq, 0.0)
            dists_chunk = cp.sqrt(dists_sq)

            # Guard against k >= n_cells (argpartition requires k < axis len)
            if k >= n_cells:
                idx = cp.argsort(dists_chunk, axis=1)[:, :k]
                row_dists = cp.take_along_axis(dists_chunk, idx, axis=1)
            else:
                idx = cp.argpartition(dists_chunk, k, axis=1)[:, :k]
                row_dists = cp.take_along_axis(dists_chunk, idx, axis=1)
                sort_order = cp.argsort(row_dists, axis=1)
                idx = cp.take_along_axis(idx, sort_order, axis=1)
                row_dists = cp.take_along_axis(row_dists, sort_order, axis=1)

            all_distances[start:end] = to_cpu(row_dists)
            all_indices[start:end] = to_cpu(idx)

        distances_arr = all_distances
        indices_arr = all_indices

    # Build sparse matrices (exclude self-neighbors)
    row_indices, col_indices, dist_values = _knn_edges(coords, indices_arr)

    connectivities, distances = _knn_matrices(
        row_indices, col_indices, dist_values, n_cells, set_diag, symmetric
    )

    return connectivities, distances


def _knn_edges(
    coords: NDArray, indices_arr: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Turn (n_cells, k+1) neighbour indices into k edges per cell.

    Drops each row's own index wherever it appears (with duplicate
    coordinates or float32 rounding it need not be column 0), else the
    farthest column, and recomputes edge lengths in float64.
    """
    n_cells, k1 = indices_arr.shape
    is_self = indices_arr == np.arange(n_cells)[:, None]
    is_self[~is_self.any(axis=1), -1] = True
    keep = ~is_self
    row_indices = np.repeat(np.arange(n_cells), k1 - 1)
    col_indices = indices_arr[keep].astype(np.int64)
    coords64 = np.asarray(coords, dtype=np.float64)
    dist_values = np.linalg.norm(coords64[row_indices] - coords64[col_indices], axis=1)
    return row_indices, col_indices, dist_values


def _knn_matrices(
    row_indices: NDArray,
    col_indices: NDArray,
    dist_values: NDArray,
    n_cells: int,
    set_diag: bool,
    symmetric: bool,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Connectivity and distance matrices from directed kNN edges.

    Directed (row i -> its k neighbours, as squidpy) unless ``symmetric``,
    which takes the union of both directions.
    """
    connectivities = sparse.csr_matrix(
        (np.ones(len(row_indices)), (row_indices, col_indices)),
        shape=(n_cells, n_cells),
    )

    distances = sparse.csr_matrix(
        (dist_values, (row_indices, col_indices)),
        shape=(n_cells, n_cells),
    )

    if symmetric:
        connectivities = (connectivities + connectivities.T).astype(bool)
        connectivities = sparse.csr_matrix(connectivities.astype(float))

        # Union of both directions; an edge stored once keeps its full distance
        distances = sparse.csr_matrix(distances.maximum(distances.T))

    if set_diag:
        connectivities.setdiag(1)
    return connectivities, distances


def _knn_graph_cpu(
    coords: NDArray,
    n_neighbors: int,
    metric: str = "euclidean",
    set_diag: bool = False,
    symmetric: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """CPU implementation using sklearn."""
    from sklearn.neighbors import NearestNeighbors

    n_cells = coords.shape[0]

    nn = NearestNeighbors(
        n_neighbors=n_neighbors + 1,
        metric=metric,
        algorithm="auto",
    )
    nn.fit(coords)
    distances_arr, indices_arr = nn.kneighbors(coords)

    # Build sparse matrices (exclude self)
    row_indices, col_indices, dist_values = _knn_edges(coords, indices_arr)

    connectivities, distances = _knn_matrices(
        row_indices, col_indices, dist_values, n_cells, set_diag, symmetric
    )

    return connectivities, distances


def radius_graph(
    coords: NDArray,
    radius: float,
    metric: str = "euclidean",
    set_diag: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """
    Build radius-based neighbor graph.

    Parameters
    ----------
    coords
        Spatial coordinates, shape (n_cells, n_dims)
    radius
        Maximum distance for neighbors
    metric
        Distance metric
    set_diag
        Set diagonal to 1

    Returns
    -------
    connectivities
        Binary connectivity matrix (sparse CSR)
    distances
        Distance matrix (sparse CSR)
    """
    from spatialgpu.core.backend import get_backend

    backend = get_backend()

    if backend.is_gpu_active:
        return _radius_graph_gpu(coords, radius, set_diag)
    else:
        return _radius_graph_cpu(coords, radius, metric, set_diag)


def _radius_graph_gpu(
    coords: NDArray,
    radius: float,
    set_diag: bool = False,
    xp=None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """GPU radius graph; ``xp`` = CuPy (default) or NumPy (same code, for tests)."""
    if xp is None:
        import cupy as xp

    n_cells = coords.shape[0]
    # Centred float64: the ||a||^2+||b||^2-2ab expansion in float32 on raw
    # Xenium-scale coordinates loses whole units (self-loops, wrong edges).
    coords_gpu = xp.asarray(coords.astype(np.float64) - coords.mean(axis=0))

    chunk_size = min(10000, n_cells)
    rows, cols, dists = [], [], []
    all_sq_norms = xp.sum(coords_gpu**2, axis=1, keepdims=True)

    for i in range(0, n_cells, chunk_size):
        end_i = min(i + chunk_size, n_cells)
        chunk_i = coords_gpu[i:end_i]
        chunk_sq_i = all_sq_norms[i:end_i]

        for j in range(0, n_cells, chunk_size):
            end_j = min(j + chunk_size, n_cells)
            chunk_j = coords_gpu[j:end_j]
            dists_sq = chunk_sq_i + all_sq_norms[j:end_j].T - 2.0 * chunk_i @ chunk_j.T
            # Expansion distances only pick candidates (with slack); edges and
            # lengths come from exact differences, self-pairs dropped by index.
            candidates = dists_sq <= (radius * (1 + 1e-6)) ** 2 + 1e-9
            local_rows, local_cols = xp.where(candidates)
            diff = coords_gpu[local_rows + i] - coords_gpu[local_cols + j]
            d_exact = xp.sqrt((diff * diff).sum(axis=1))
            keep = (d_exact <= radius) & (local_rows + i != local_cols + j)
            rows.append(_host(local_rows[keep]) + i)
            cols.append(_host(local_cols[keep]) + j)
            dists.append(_host(d_exact[keep]))

    all_rows = np.concatenate(rows) if rows else np.array([], dtype=np.int64)
    all_cols = np.concatenate(cols) if cols else np.array([], dtype=np.int64)
    all_dists = np.concatenate(dists) if dists else np.array([], dtype=np.float64)

    connectivities = sparse.csr_matrix(
        (np.ones(len(all_rows)), (all_rows, all_cols)), shape=(n_cells, n_cells)
    )
    # Like the CPU path (sklearn + eliminate_zeros): coincident distinct cells
    # are connected but have no stored distance.
    distances = sparse.csr_matrix(
        (all_dists, (all_rows, all_cols)), shape=(n_cells, n_cells)
    )
    distances.eliminate_zeros()
    if set_diag:
        connectivities.setdiag(1)
    return connectivities, distances


def _host(a) -> NDArray:
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _radius_graph_cpu(
    coords: NDArray,
    radius: float,
    metric: str = "euclidean",
    set_diag: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """CPU implementation of radius graph."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(radius=radius, metric=metric, algorithm="auto")
    nn.fit(coords)

    connectivities = nn.radius_neighbors_graph(coords, mode="connectivity")
    distances = nn.radius_neighbors_graph(coords, mode="distance")

    # Remove self-connections
    connectivities.setdiag(0)
    distances.setdiag(0)
    connectivities.eliminate_zeros()
    distances.eliminate_zeros()

    if set_diag:
        connectivities.setdiag(1)

    return connectivities.tocsr(), distances.tocsr()


def delaunay_graph(
    coords: NDArray,
    set_diag: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """
    Build Delaunay triangulation-based neighbor graph.

    Parameters
    ----------
    coords
        Spatial coordinates, shape (n_cells, 2) - must be 2D
    set_diag
        Set diagonal to 1

    Returns
    -------
    connectivities
        Binary connectivity matrix (sparse CSR)
    distances
        Distance matrix (sparse CSR)
    """
    if coords.shape[1] != 2:
        raise ValueError("Delaunay graph requires 2D coordinates")

    n_cells = coords.shape[0]

    # Compute Delaunay triangulation
    tri = Delaunay(coords)

    # Extract unique edges from triangulation (vectorized)
    s = tri.simplices
    edge_pairs = np.concatenate(
        [
            np.sort(s[:, [0, 1]], axis=1),
            np.sort(s[:, [0, 2]], axis=1),
            np.sort(s[:, [1, 2]], axis=1),
        ],
        axis=0,
    )
    edges = np.unique(edge_pairs, axis=0)

    if len(edges) == 0:
        connectivities = sparse.csr_matrix((n_cells, n_cells))
        distances = sparse.csr_matrix((n_cells, n_cells))
    else:
        rows = np.concatenate([edges[:, 0], edges[:, 1]])
        cols = np.concatenate([edges[:, 1], edges[:, 0]])

        # Compute distances
        dists = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
        dists = np.concatenate([dists, dists])

        connectivities = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(n_cells, n_cells),
        )
        distances = sparse.csr_matrix(
            (dists, (rows, cols)),
            shape=(n_cells, n_cells),
        )

    if set_diag:
        connectivities.setdiag(1)

    return connectivities, distances


def _spectral_transform(adj: sparse.csr_matrix) -> sparse.csr_matrix:
    """Apply spectral transformation to adjacency matrix."""
    # Compute degree matrix
    degrees = np.array(adj.sum(axis=1)).flatten()
    degrees[degrees == 0] = 1  # Avoid division by zero

    # D^{-1/2} A D^{-1/2}
    d_inv_sqrt = sparse.diags(1.0 / np.sqrt(degrees))
    return d_inv_sqrt @ adj @ d_inv_sqrt


def _prune_by_percentile(
    connectivities: sparse.csr_matrix,
    distances: sparse.csr_matrix,
    percentile: float,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Drop edges longer than ``percentile`` of the edge distances (squidpy's
    PercentilePostprocessor). Diagonal entries are not edges."""
    d = distances.tocoo()
    edges = d.data[d.row != d.col]
    if edges.size == 0:
        return connectivities, distances
    threshold = np.percentile(edges, percentile)
    long_edges = sparse.csr_matrix(distances > threshold)
    connectivities = sparse.csr_matrix(
        connectivities - connectivities.multiply(long_edges)
    )
    distances = sparse.csr_matrix(distances - distances.multiply(long_edges))
    connectivities.eliminate_zeros()
    distances.eliminate_zeros()
    return connectivities, distances


def _cosine_transform(adj: sparse.csr_matrix) -> sparse.csr_matrix:
    """Cosine similarity between adjacency rows (squidpy's transform="cosine").

    Two cells are similar when they share neighbours; coordinates are not
    used, so the result does not depend on where the tissue sits.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    return sparse.csr_matrix(cosine_similarity(adj, dense_output=False))
