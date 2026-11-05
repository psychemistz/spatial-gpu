"""Spatial correlation analysis via Moran's I statistic.

Implements univariate, bivariate, and pairwise Moran's I with permutation
testing, plus an RBF-kernel spatial weight matrix builder. Translated from
SpaCET R package extensions.R (calWeights + SpatialCorrelation).

Reference: Ru et al., Nature Communications 14, 568 (2023)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import KDTree

from spatialgpu.core.array_utils import ensure_dense, to_dense_float64
from spatialgpu.deconvolution._keys import KEY_SPATIAL_CORR, UNS_SPACET
from spatialgpu.deconvolution.reference import load_lr_database

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)

_GPU_CHUNK = 5000


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def cal_weights(
    adata: ad.AnnData,
    radius: float = 200.0,
    k: int | None = None,
    sigma: float = 100.0,
    diag_as_zero: bool = True,
) -> sparse.csr_matrix:
    """Compute spatial weight matrix using an RBF (Gaussian) kernel.

    For each spot, finds all neighbors within *radius* micrometers and assigns
    a weight ``w = exp(-d^2 / (2 * sigma^2))``. Uses a KD-tree for efficient
    radius-based neighbor search (equivalent to RANN::nn2 in R).

    Parameters
    ----------
    adata : AnnData
        Must contain ``adata.obs['coordinate_x_um']`` and
        ``adata.obs['coordinate_y_um']`` (micrometer coordinates).
    radius : float
        Radius cutoff in micrometers. Default: 200.
    k : int or None
        Maximum number of nearest neighbors. None uses all within radius.
    sigma : float
        Free parameter for the RBF kernel. Default: 100.
    diag_as_zero : bool
        If True (default), set diagonal entries to zero (exclude self-weights).

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse weight matrix of shape (n_spots, n_spots). Row and column
        ordering follows ``adata.obs_names``.
    """
    coords = np.column_stack(
        [
            adata.obs["coordinate_x_um"].values.astype(np.float64),
            adata.obs["coordinate_y_um"].values.astype(np.float64),
        ]
    )
    n_spots = coords.shape[0]

    from spatialgpu.core.backend import get_backend

    logger.info(
        "Building weight matrix: %d spots, radius=%.0f um, sigma=%.0f.",
        n_spots,
        radius,
        sigma,
    )

    if get_backend().is_gpu_active and n_spots > 1000:
        rows, cols = _radius_pairs_gpu(coords, radius)
    else:
        rows, cols = _radius_pairs_cpu(coords, radius)

    W = _weights_from_pairs(coords, rows, cols, radius, sigma, k, diag_as_zero)
    logger.info("Weight matrix: %d non-zero entries.", W.nnz)
    return W


def _radius_pairs_cpu(coords: np.ndarray, radius: float):
    """Row-major (row, col) pairs within *radius*, cols sorted within each row."""
    tree = KDTree(coords)
    neighbors = tree.query_ball_tree(tree, r=radius)
    rows = [np.full(len(nb), i, dtype=np.intp) for i, nb in enumerate(neighbors)]
    cols = [np.asarray(nb, dtype=np.intp) for nb in neighbors]
    if not rows:
        return np.array([], dtype=np.intp), np.array([], dtype=np.intp)
    return np.concatenate(rows), np.concatenate(cols)


def _weights_from_pairs(
    coords: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    radius: float,
    sigma: float,
    k: int | None,
    diag_as_zero: bool,
) -> sparse.csr_matrix:
    """Shared CPU/GPU finishing: exact distances, RBF, top-k, optional identity."""
    n_spots = coords.shape[0]
    rows = np.asarray(rows, dtype=np.intp)
    cols = np.asarray(cols, dtype=np.intp)
    off = rows != cols
    rows, cols = rows[off], cols[off]
    diffs = coords[rows] - coords[cols]
    dists = np.sqrt(np.sum(diffs**2, axis=1))
    valid = (dists > 0) & (dists <= radius)
    rows, cols, dists = rows[valid], cols[valid], dists[valid]
    vals = np.exp(-(dists**2) / (2.0 * sigma**2))

    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n_spots, n_spots))

    # Optionally limit to k nearest neighbors per spot
    if k is not None and k < n_spots:
        for i in range(n_spots):
            start, end = W.indptr[i], W.indptr[i + 1]
            nnz_row = end - start
            if nnz_row > k:
                keep = np.argpartition(W.data[start:end], -k)[-k:]
                mask = np.ones(nnz_row, dtype=bool)
                mask[keep] = False
                W.data[start:end][mask] = 0.0
        W.eliminate_zeros()

    if not diag_as_zero:
        W = W + sparse.eye(n_spots, dtype=np.float64, format="csr")

    return W


def spatial_correlation(
    adata: ad.AnnData,
    mode: str,
    item: np.ndarray | pd.DataFrame | list[str] | None = None,
    W: sparse.spmatrix | None = None,
    n_permutation: int = 1000,
) -> ad.AnnData:
    """Calculate spatial correlation using Moran's I statistic.

    Supports univariate (single-gene), bivariate (ligand-receptor pair), and
    pairwise (all-vs-all) modes. Uses permutation testing with BH correction
    for univariate and bivariate modes.

    Parameters
    ----------
    adata : AnnData
        Spatial transcriptomics data (spots x genes) with raw counts in X.
    mode : str
        One of ``"univariate"``, ``"bivariate"``, ``"pairwise"``.
    item : array-like or None
        - Univariate: list/array of gene names (None = all genes).
        - Bivariate: DataFrame or 2-column array of (ligand, receptor) pairs
          (None = Ramilowski2015 L-R database).
        - Pairwise: ignored.
    W : sparse matrix or None
        Spatial weight matrix. If None, will be computed using ``cal_weights``.
    n_permutation : int
        Number of permutations for significance testing. Default: 1000.

    Returns
    -------
    AnnData
        Results stored in ``adata.uns['spacet']['SpatialCorrelation'][mode]``:
        - Univariate/bivariate: DataFrame with columns
          ``p.Moran_I``, ``p.Moran_Z``, ``p.Moran_P``, ``p.Moran_Padj``
        - Pairwise: dense matrix of pairwise Moran's I values
    """
    # ---- Validate inputs and prepare weight matrix ----
    W, adata_sub = _validate_and_prepare_weights(adata, mode, W)

    # ---- Step 1: Normalize with VST-equivalent ----
    logger.info(
        "Step 1: Normalize count matrix with variance stabilizing transformation."
    )
    mat = _vst_normalize(adata_sub)  # genes x spots (dense, float64)

    # ---- Step 2: Filter genes and resolve items ----
    logger.info("Step 2: Calculate Moran's I.")
    gene_names = np.array(adata_sub.var_names)
    mat, gene_names, item_df = _filter_genes_and_resolve_items(
        mat, gene_names, mode, item
    )

    # ---- Step 3: Standardize each gene (z-score with population std) ----
    _zscore_rows(mat)

    # ---- Step 4: Compute Moran's I ----
    W_sum = W.sum()

    if mode in ("univariate", "bivariate"):
        gene_to_idx = {g: i for i, g in enumerate(gene_names)}
        result_df = _compute_permutation_moran(
            mat, W, W_sum, mode, gene_names, item_df, gene_to_idx, n_permutation
        )
    else:
        result_df = _compute_pairwise_moran(mat, W, W_sum, gene_names)

    # ---- Store results ----
    _store_result(adata, mode, result_df)

    return adata


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_VALID_MODES = ("univariate", "bivariate", "pairwise")
_PERMUTATION_SEED = 123456


def _validate_and_prepare_weights(
    adata: ad.AnnData,
    mode: str,
    W: sparse.spmatrix | None,
) -> tuple[sparse.csr_matrix, ad.AnnData]:
    """Validate mode, compute/ensure W is sparse, and remove island spots.

    Returns the (possibly subsetted) weight matrix and AnnData view.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of {_VALID_MODES}.")

    if W is None:
        W = cal_weights(adata)
    if not sparse.issparse(W):
        W = sparse.csr_matrix(W)

    # Remove island spots (zero row/col sums)
    col_sums = np.asarray(W.sum(axis=0)).ravel()
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    valid_mask = (col_sums > 0) & (row_sums > 0)

    if not valid_mask.all():
        n_removed = (~valid_mask).sum()
        logger.info("Removing %d island spots with zero weight sums.", n_removed)
        valid_idx = np.where(valid_mask)[0]
        W = W[valid_idx][:, valid_idx]
        adata_sub = adata[valid_mask].copy()
    else:
        adata_sub = adata

    return W, adata_sub


def _filter_genes_and_resolve_items(
    mat: np.ndarray,
    gene_names: np.ndarray,
    mode: str,
    item: np.ndarray | pd.DataFrame | list[str] | None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame | None]:
    """Filter the expression matrix to relevant genes and resolve item pairs.

    Returns (filtered_mat, filtered_gene_names, item_df_or_None).
    For univariate/pairwise modes, item_df is None.
    """
    item_df = None

    if item is not None:
        if mode == "bivariate":
            item_df = _parse_bivariate_item(item)
            all_genes_needed = set(item_df["L"].values) | set(item_df["R"].values)
            gene_mask = np.isin(gene_names, list(all_genes_needed))
            mat = mat[gene_mask]
            gene_names = gene_names[gene_mask]
        else:
            # Univariate: filter to specified genes
            item_genes = np.asarray(item)
            gene_mask = np.isin(gene_names, item_genes)
            mat = mat[gene_mask]
            gene_names = gene_names[gene_mask]
    elif mode == "bivariate":
        item_df = _load_default_lr_pairs()
        all_genes_needed = set(item_df["L"].values) | set(item_df["R"].values)
        gene_mask = np.isin(gene_names, list(all_genes_needed))
        mat = mat[gene_mask]
        gene_names = gene_names[gene_mask]

    # For bivariate, filter pairs to those with both genes present
    if mode == "bivariate":
        gene_set = set(gene_names)
        pair_mask = item_df["L"].isin(gene_set) & item_df["R"].isin(gene_set)
        item_df = item_df[pair_mask].reset_index(drop=True)
        if len(item_df) == 0:
            raise ValueError(
                "No valid ligand-receptor pairs found in the expression data."
            )
        logger.info("Testing %d ligand-receptor pairs.", len(item_df))

    return mat, gene_names, item_df


def _parse_bivariate_item(item: np.ndarray | pd.DataFrame) -> pd.DataFrame:
    """Convert a user-supplied bivariate item to a DataFrame with L/R columns."""
    if isinstance(item, pd.DataFrame):
        item_df = item.copy()
        item_df.columns = ["L", "R"]
    else:
        item_arr = np.asarray(item)
        item_df = pd.DataFrame({"L": item_arr[:, 0], "R": item_arr[:, 1]})
    return item_df


def _load_default_lr_pairs() -> pd.DataFrame:
    """Load the Ramilowski2015 L-R database and return as L/R DataFrame."""
    lr_db = load_lr_database()
    lr_cols = lr_db.columns
    if len(lr_cols) >= 4:
        return pd.DataFrame(
            {"L": lr_db.iloc[:, 1].values, "R": lr_db.iloc[:, 3].values}
        )
    return pd.DataFrame({"L": lr_db.iloc[:, 0].values, "R": lr_db.iloc[:, 1].values})


def _zscore_rows(mat: np.ndarray) -> None:
    """Standardize each row of *mat* in-place (population std, zero-std safe)."""
    N = mat.shape[1]
    row_means = mat.mean(axis=1, keepdims=True)
    mat -= row_means
    row_std = np.sqrt(np.sum(mat**2, axis=1, keepdims=True) / N)
    zero_std = (row_std == 0).ravel()
    row_std[row_std == 0] = 1.0  # avoid div-by-zero
    mat /= row_std
    mat[zero_std, :] = 0.0


def _moran_permutation_univariate(
    mat: np.ndarray,
    W: sparse.spmatrix,
    n_perm: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Run permutation test for univariate Moran's I.

    Returns an (n_genes, n_perm + 1) array where the last column is observed.
    """
    N = mat.shape[1]
    n_items = mat.shape[0]
    moran_perm = np.full((n_items, n_perm + 1), np.nan, dtype=np.float64)

    for p in range(n_perm):
        random_order = rng.permutation(N)
        X_perm = mat[:, random_order]
        XW = ensure_dense(X_perm @ W)
        moran_perm[:, p] = np.sum(XW * X_perm, axis=1)

    # Observed (last column)
    XW_obs = ensure_dense(mat @ W)
    moran_perm[:, n_perm] = np.sum(XW_obs * mat, axis=1)

    return moran_perm


def _moran_permutation_bivariate(
    mat: np.ndarray,
    W: sparse.spmatrix,
    l_indices: np.ndarray,
    r_indices: np.ndarray,
    n_perm: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Run permutation test for bivariate Moran's I.

    Returns an (n_pairs, n_perm + 1) array where the last column is observed.
    """
    N = mat.shape[1]
    n_items = len(l_indices)
    moran_perm = np.full((n_items, n_perm + 1), np.nan, dtype=np.float64)

    for p in range(n_perm):
        random_order = rng.permutation(N)
        X_perm = mat[:, random_order]
        X_perm_L = X_perm[l_indices, :]
        X_perm_R = X_perm[r_indices, :]

        XW = ensure_dense(X_perm_L @ W)
        moran_perm[:, p] = np.sum(XW * X_perm_R, axis=1)

    # Observed (last column)
    XW_obs = ensure_dense(mat[l_indices, :] @ W)
    moran_perm[:, n_perm] = np.sum(XW_obs * mat[r_indices, :], axis=1)

    return moran_perm


def _moran_pvalues(
    moran_perm: np.ndarray,
    n_perm: int,
    item_names: np.ndarray,
    mode: str,
) -> pd.DataFrame:
    """Compute Z-scores, p-values, BH adjustment, and return a result DataFrame."""
    from statsmodels.stats.multitest import multipletests

    moran_I = moran_perm[:, n_perm]

    # Z-score: (observed - mean(permutations)) / std(permutations)
    perm_mean = np.mean(moran_perm[:, :n_perm], axis=1)
    perm_std = np.std(moran_perm[:, :n_perm], axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        moran_Z = np.where(perm_std > 0, (moran_I - perm_mean) / perm_std, 0.0)

    # P-value: (count of permutations >= observed + 1) / (n_perm + 1)
    observed = moran_I.reshape(-1, 1)
    perm_values = moran_perm[:, :n_perm]
    moran_P = (np.sum(perm_values >= observed, axis=1) + 1) / (n_perm + 1)

    # BH adjustment
    _, moran_Padj, _, _ = multipletests(moran_P, method="fdr_bh")

    result_df = pd.DataFrame(
        {
            "p.Moran_I": moran_I,
            "p.Moran_Z": moran_Z,
            "p.Moran_P": moran_P,
            "p.Moran_Padj": moran_Padj,
        },
        index=item_names,
    )

    result_df = result_df.sort_values(
        by=["p.Moran_Padj", "p.Moran_I"],
        ascending=[True, False],
    )

    logger.info(
        "Moran's I (%s): %d items tested, %d significant (Padj < 0.05).",
        mode,
        len(result_df),
        (result_df["p.Moran_Padj"] < 0.05).sum(),
    )

    return result_df


def _compute_permutation_moran(
    mat: np.ndarray,
    W: sparse.spmatrix,
    W_sum: float,
    mode: str,
    gene_names: np.ndarray,
    item_df: pd.DataFrame | None,
    gene_to_idx: dict[str, int],
    n_permutation: int,
) -> pd.DataFrame:
    """Orchestrate univariate or bivariate permutation Moran's I."""
    rng = np.random.RandomState(_PERMUTATION_SEED)

    if mode == "univariate":
        item_names = gene_names.copy()
        moran_perm = _moran_permutation_univariate(mat, W, n_permutation, rng)
    else:  # bivariate
        item_names = np.array(
            [
                f"{lig}_{rec}"
                for lig, rec in zip(item_df["L"].values, item_df["R"].values)
            ]
        )
        l_indices = np.array([gene_to_idx[g] for g in item_df["L"].values])
        r_indices = np.array([gene_to_idx[g] for g in item_df["R"].values])
        moran_perm = _moran_permutation_bivariate(
            mat, W, l_indices, r_indices, n_permutation, rng
        )

    # Normalize by sum of weights
    moran_perm /= W_sum

    return _moran_pvalues(moran_perm, n_permutation, item_names, mode)


def _compute_pairwise_moran(
    mat: np.ndarray,
    W: sparse.spmatrix,
    W_sum: float,
    gene_names: np.ndarray,
) -> pd.DataFrame:
    """Compute pairwise Moran's I matrix: I = (Z @ W @ Z.T) / sum(W)."""
    XW = ensure_dense(mat @ W)

    moran_matrix = XW @ mat.T / W_sum

    result_df = pd.DataFrame(moran_matrix, index=gene_names, columns=gene_names)

    logger.info(
        "Pairwise Moran's I: %d x %d matrix computed.",
        result_df.shape[0],
        result_df.shape[1],
    )

    return result_df


def _store_result(adata: ad.AnnData, mode: str, result_df: pd.DataFrame) -> None:
    """Store correlation results into adata.uns['spacet']['SpatialCorrelation']."""
    if UNS_SPACET not in adata.uns:
        adata.uns[UNS_SPACET] = {}
    if KEY_SPATIAL_CORR not in adata.uns[UNS_SPACET]:
        adata.uns[UNS_SPACET][KEY_SPATIAL_CORR] = {}
    adata.uns[UNS_SPACET][KEY_SPATIAL_CORR][mode] = result_df


def _radius_pairs_gpu(coords: np.ndarray, radius: float):
    """Candidate (row, col) pairs within *radius* via chunked GPU cdist.

    Same row-major, col-sorted order as ``_radius_pairs_cpu``. A tiny slack on
    the radius absorbs FMA rounding; ``_weights_from_pairs`` applies the exact
    host-side cutoff so CPU and GPU produce identical matrices.
    """
    import cupy as cp

    from spatialgpu.core.gpu_ops import gpu_cdist

    n_spots = coords.shape[0]
    coords_gpu = cp.asarray(coords)
    chunk_size = min(_GPU_CHUNK, n_spots)
    cutoff = radius * (1.0 + 1e-9)
    rows_list, cols_list = [], []

    for i in range(0, n_spots, chunk_size):
        dists = gpu_cdist(coords_gpu[i : i + chunk_size], coords_gpu, row_offset=i)
        local_rows, local_cols = cp.where(dists <= cutoff)
        rows_list.append(cp.asnumpy(local_rows).astype(np.intp) + i)
        cols_list.append(cp.asnumpy(local_cols).astype(np.intp))
        del dists

    if not rows_list:
        return np.array([], dtype=np.intp), np.array([], dtype=np.intp)
    return np.concatenate(rows_list), np.concatenate(cols_list)


def _vst_normalize(adata: ad.AnnData) -> np.ndarray:
    """Variance-stabilizing normalization for spatial correlation.

    Parameters
    ----------
    adata : AnnData
        Spatial transcriptomics data (spots x genes) with raw counts.

    Returns
    -------
    np.ndarray
        Dense matrix of shape (genes, spots) with VST-normalized values.
    """
    return _vst_normalize_python(adata)


def _vst_normalize_python(adata: ad.AnnData) -> np.ndarray:
    """Python fallback VST normalization (approximation)."""
    import scanpy as sc

    adata_norm = adata.copy()
    sc.pp.normalize_total(adata_norm, target_sum=1e4)
    sc.pp.log1p(adata_norm)

    X = adata_norm.X
    mat = to_dense_float64(X).T

    n_expressing = np.sum(mat > 0, axis=1)
    keep_mask = n_expressing >= 5
    mat[~keep_mask, :] = 0.0

    return mat
