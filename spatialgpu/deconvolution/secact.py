"""Secreted protein activity analysis for spatial transcriptomics.

Wraps SecActPy for activity inference and implements downstream analysis:
  1. Activity inference via ridge regression (delegates to secactpy)
  2. Signaling pattern discovery via NMF
  3. Signaling velocity (source→sink arrows)
  4. Spatial cell-cell communication (CCC)
  5. Cox proportional hazards regression

Reference: SecAct R package (downstream.R)
"""

from __future__ import annotations

import importlib
import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.spatial import KDTree

from spatialgpu.core._deprecation import warn_ignored
from spatialgpu.deconvolution._keys import (
    KEY_PATTERN,
    KEY_SECACT,
    KEY_SECRETED_PROTEIN_ACTIVITY,
    UNS_SPACET,
)
from spatialgpu.deconvolution.gene_symbols import (
    map_to_panel,
    rm_duplicates,
    transfer_symbol,
)
from spatialgpu.deconvolution.spatial_correlation import cal_weights

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _import_secactpy():
    """Import secactpy, raising a clear error if not installed."""
    try:
        return importlib.import_module("secactpy")
    except ModuleNotFoundError:
        raise ImportError(
            "secactpy is required for SecAct analysis. "
            "Install it with: pip install secactpy>=0.2.3 "
            "or: pip install spatial-gpu[secact]"
        ) from None


def _ensure_secact(adata: ad.AnnData) -> dict:
    """Return adata.uns['spacet']['SecAct_output'], creating if absent."""
    if UNS_SPACET not in adata.uns:
        adata.uns[UNS_SPACET] = {}
    spacet = adata.uns[UNS_SPACET]
    if KEY_SECACT not in spacet:
        spacet[KEY_SECACT] = {}
    return spacet[KEY_SECACT]


def _get_expression_matrix(adata: ad.AnnData) -> pd.DataFrame:
    """Extract raw counts as DataFrame (genes × spots)."""
    X = adata.X
    if sparse.issparse(X):
        dense_gb = X.shape[0] * X.shape[1] * 8 / 1e9
        if dense_gb > 4:
            warnings.warn(
                f"Densifying {X.shape} sparse expression matrix ({dense_gb:.1f} GB). "
                f"Consider subsetting genes.",
                ResourceWarning,
                stacklevel=2,
            )
        X = X.toarray()
    return pd.DataFrame(
        X.T,
        index=adata.var_names.tolist(),
        columns=adata.obs_names.tolist(),
    )


def _normalize_tpm(expr: pd.DataFrame, scale_factor: float = 1e5) -> pd.DataFrame:
    """Normalize to TPM and log2-transform. Matches R: sweep + log2(x+1)."""
    col_sums = expr.sum(axis=0)
    col_sums = col_sums.replace(0, 1)  # avoid division by zero
    normed = expr.div(col_sums, axis=1) * scale_factor
    return np.log2(normed + 1)


def _transfer_symbol(genes: list[str]) -> list[str]:
    """Current NCBI symbols for ``genes``, as SecAct R's transferSymbol()."""
    return transfer_symbol(genes).tolist()


def _rm_duplicates(df: pd.DataFrame, displaced=False) -> pd.DataFrame:
    """One row per gene, in the original order, as SecAct R's rm_duplicates():
    the row with the highest total, the first on a tie. ``displaced`` rows
    (see ``map_to_panel``) are never chosen."""
    if not df.index.duplicated().any():
        return df
    totals = np.where(displaced, -np.inf, df.sum(axis=1).to_numpy())
    return df.iloc[rm_duplicates(df.index, row_sums=totals)]


def _prepare_expression(
    adata: ad.AnnData, scale_factor: float, proteins=()
) -> pd.DataFrame:
    """Genes x spots: symbols transferred, duplicates removed, TPM + log2.

    A gene in ``proteins`` (signature names) keeps the spelling used there: its
    own row if the data has that name, else the row with its symbol, so an
    older name in the signature (CytoSig's ``GMCSF``) still finds its gene.
    """
    expr = _get_expression_matrix(adata)
    proteins = list(proteins)
    expr.index, displaced = map_to_panel(expr.index, proteins)
    expr = _rm_duplicates(expr, displaced)
    present = set(proteins)
    spelling = {
        symbol: name
        for name, symbol in zip(proteins, _transfer_symbol(proteins))
        if symbol not in present and name not in expr.index
    }
    expr.index = [spelling.get(g, g) for g in expr.index]
    return _normalize_tpm(expr, scale_factor)


def _expression_row(
    adata: ad.AnnData, gene: str, scale_factor: float | None = None
) -> pd.Series | None:
    """One gene's row of the expression matrix, without densifying it.

    Same values as that row of ``_prepare_expression(adata, scale_factor, [gene])``
    (raw values without ``scale_factor``), indexed by spot. Returns None if the gene is absent.
    """
    names, displaced = map_to_panel(adata.var_names, [gene])
    hits = np.flatnonzero(names == gene)
    if hits.size == 0:
        hits = np.flatnonzero(names == _transfer_symbol([gene])[0])
    if hits.size == 0:
        return None
    X = adata.X
    X = X.tocsc() if sparse.issparse(X) else np.asarray(X)
    totals = np.asarray(X.sum(axis=0), dtype=np.float64).ravel()
    kept = np.zeros(len(names), dtype=bool)
    kept[rm_duplicates(names, row_sums=np.where(displaced, -np.inf, totals))] = True
    row_idx = hits[kept[hits]][0]
    col = X[:, [row_idx]]
    row = np.asarray(col.toarray() if sparse.issparse(col) else col, np.float64)
    row = row.ravel()
    if scale_factor is not None:
        col_sums = np.asarray(X[:, kept].sum(axis=1), dtype=np.float64).ravel()
        col_sums[col_sums == 0] = 1  # avoid division by zero
        row = np.log2(row / col_sums * scale_factor + 1)
    return pd.Series(row, index=adata.obs_names.tolist(), name=gene)


# ---------------------------------------------------------------------------
# 1. Activity Inference
# ---------------------------------------------------------------------------


def secact_inference(
    adata: ad.AnnData,
    sig_matrix: str = "secact",
    scale_factor: float = 1e5,
    is_spot_level: bool = True,
    cell_type_col: str | None = None,
    is_group_sig: bool | None = None,
    is_group_cor: float = 0.9,
    lambda_: float = 5e5,
    n_rand: int = 1000,
    seed: int = 0,
    backend: str = "auto",
    verbose: bool = False,
) -> ad.AnnData:
    """Infer secreted protein activity from spatial transcriptomics data.

    Delegates to ``secactpy.secact_activity_inference_st()`` and stores
    results in ``adata.uns['spacet']['SecAct_output']['SecretedProteinActivity']``.

    Parameters
    ----------
    adata : AnnData
        Spatial transcriptomics data with raw counts in X.
    sig_matrix : str
        Signature matrix name: "secact", "cytosig", or path to custom file.
    scale_factor : float
        Normalization scale factor. Default: 1e5.
    is_spot_level : bool
        If True, compute activity per spot. If False, aggregate by cell type.
    cell_type_col : str, optional
        Column in adata.obs for cell type annotations (used when
        is_spot_level=False).
    is_group_sig : bool or None
        Group similar signatures by correlation. None = auto.
    is_group_cor : float
        Correlation threshold for grouping. Default: 0.9.
    lambda_ : float
        Ridge regularization parameter. Default: 5e5.
    n_rand : int
        Number of permutations. Default: 1000.
    seed : int
        Random seed. Default: 0 (exact R compatibility).
    backend : str
        Computation backend: "auto", "numpy", "cupy".
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData with results in adata.uns['spacet']['SecAct_output']
    """
    secactpy = _import_secactpy()
    secact_out = _ensure_secact(adata)

    result = secactpy.secact_activity_inference_st(
        input_data=adata,
        is_spot_level=is_spot_level,
        cell_type_col=cell_type_col,
        scale_factor=scale_factor,
        sig_matrix=sig_matrix,
        is_group_sig=is_group_sig,
        is_group_cor=is_group_cor,
        lambda_=lambda_,
        n_rand=n_rand,
        seed=seed,
        backend=backend,
        verbose=verbose,
    )

    secact_out[KEY_SECRETED_PROTEIN_ACTIVITY] = result
    logger.info(
        "SecAct inference done: %d proteins × %d spots",
        result["zscore"].shape[0],
        result["zscore"].shape[1],
    )
    return adata


# ---------------------------------------------------------------------------
# 2. Signaling Pattern Discovery (NMF)
# ---------------------------------------------------------------------------


def _sp_correlation_filter(
    act_new: pd.DataFrame,
    expr_aggr: pd.DataFrame,
    vectorized: bool = False,
    xp=np,
) -> pd.DataFrame:
    """Spearman r/p of activity vs neighbour-aggregated expression, per protein.

    Returns a DataFrame indexed like ``act_new`` with columns r, p, padj.
    Proteins without an expression row, or with a constant row (r undefined),
    get NaN and are left out of the BH family, as scipy.stats.spearmanr does.

    ``vectorized=False`` loops scipy.stats.spearmanr (the reference).
    ``vectorized=True`` ranks all rows at once with ``xp`` (NumPy or CuPy).
    """
    common = [g for g in act_new.index if g in expr_aggr.index]
    r = pd.Series(np.nan, index=act_new.index)
    p = pd.Series(np.nan, index=act_new.index)

    if common and not vectorized:
        for gene in common:
            r[gene], p[gene] = stats.spearmanr(
                act_new.loc[gene].values, expr_aggr.loc[gene].values
            )
    elif common:
        if xp is np:
            from scipy.stats import rankdata

            def _rank(a):
                return rankdata(a, method="average", axis=1)

        else:
            from spatialgpu.core.gpu_ops import gpu_rankdata

            def _rank(a):
                return gpu_rankdata(a, method="average", axis=1)

        a = _rank(xp.asarray(act_new.loc[common].values, dtype=xp.float64))
        e = _rank(xp.asarray(expr_aggr.loc[common].values, dtype=xp.float64))
        a = a - a.mean(axis=1, keepdims=True)
        e = e - e.mean(axis=1, keepdims=True)
        num = (a * e).sum(axis=1)
        den = xp.sqrt((a**2).sum(axis=1) * (e**2).sum(axis=1))
        # A constant row has no defined correlation: NaN (as scipy gives),
        # which also keeps it out of the BH family. r=0 would add a p=1 test.
        r_vals = xp.where(den == 0, xp.nan, num / xp.where(den == 0, 1.0, den))
        r_vals = r_vals.get() if xp is not np else r_vals
        n_obs = a.shape[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_vals = r_vals * np.sqrt((n_obs - 2) / (1 - r_vals**2 + 1e-300))
        r[common] = r_vals
        p[common] = 2 * stats.t.sf(np.abs(t_vals), df=n_obs - 2)

    corr_df = pd.DataFrame({"r": r, "p": p})
    padj = np.full(len(corr_df), np.nan)
    valid = ~corr_df["p"].isna()
    if valid.any():
        from statsmodels.stats.multitest import multipletests

        _, padj[valid.values], _, _ = multipletests(
            corr_df.loc[valid, "p"].values, method="fdr_bh"
        )
    corr_df["padj"] = padj
    return corr_df


def secact_signaling_patterns(
    adata: ad.AnnData,
    k: int | list[int] = 3,
    scale_factor: float = 1e5,
    radius: float = 200.0,
    sigma: float = 100.0,
    seed: int = 123456,
) -> ad.AnnData:
    """Discover signaling patterns via NMF on activity z-scores.

    Equivalent to ``SecAct.signaling.pattern()`` in R.

    Steps:
      1. Filter secreted proteins by Spearman correlation between
         activity and neighbor-aggregated expression (r > 0.05, padj < 0.01).
      2. Run NMF on the filtered, non-negative activity matrix.

    The neighbor aggregation is a weighted *sum* (expression @ RBF weights,
    not row-normalised), as in R's SecAct. Where spot density varies (tissue
    edges, scattered spots) the number of neighbors therefore enters the
    aggregated value; on a regular Visium grid it only affects edge spots.

    Parameters
    ----------
    adata : AnnData
        Must have SecAct activity results.
    k : int or list[int]
        Number of NMF factors. If a list, selects optimal k by silhouette.
    scale_factor : float
        TPM normalization scale factor.
    radius : float
        Spatial weight radius (micrometers).
    sigma : float
        RBF kernel sigma.
    seed : int
        NMF random seed. Default: 123456 (matches R).

    Returns
    -------
    AnnData with results in adata.uns['spacet']['SecAct_output']['pattern']
    """
    from sklearn.decomposition import NMF
    from sklearn.metrics import silhouette_score

    secact_out = _ensure_secact(adata)
    if KEY_SECRETED_PROTEIN_ACTIVITY not in secact_out:
        raise ValueError("Run secact_inference() first.")

    act = secact_out[KEY_SECRETED_PROTEIN_ACTIVITY]["zscore"].copy()
    act = act.clip(lower=0)  # clip negative z-scores to 0

    # Step 1: Filter by Spearman correlation with neighbor-aggregated expression
    logger.info("Step 1. Filtering secreted proteins")

    expr = _prepare_expression(adata, scale_factor, act.index)

    # Compute spatial weights
    weights = cal_weights(adata, radius=radius, sigma=sigma, diag_as_zero=True)

    # Align spots: only keep spots present in both weight matrix and activity
    spot_names = adata.obs_names.tolist()
    common_spots = [s for s in spot_names if s in act.columns and s in expr.columns]
    act_new = act[common_spots]
    expr_new = expr[common_spots]
    spot_idx = adata.obs_names.get_indexer(common_spots)
    weights = weights[spot_idx][:, spot_idx]

    # Use sparse matmul to avoid dense n×n weight matrix
    if sparse.issparse(weights):
        # dense @ sparse is a dense ndarray
        expr_new_aggr = np.asarray(expr_new.values @ weights)
    else:
        expr_new_aggr = expr_new.values @ np.asarray(weights)

    expr_new_aggr = pd.DataFrame(
        expr_new_aggr, index=expr_new.index, columns=common_spots
    )

    # Spearman correlation for each secreted protein (vectorized on GPU)
    from spatialgpu.core.backend import get_backend as _get_backend

    _backend = _get_backend()
    if _backend.is_gpu_active:
        import cupy as cp

        corr_df = _sp_correlation_filter(act_new, expr_new_aggr, vectorized=True, xp=cp)
    else:
        corr_df = _sp_correlation_filter(act_new, expr_new_aggr)

    # Filter: r > 0.05 and padj < 0.01
    keep_mask = ~corr_df["r"].isna() & (corr_df["r"] > 0.05) & (corr_df["padj"] < 0.01)
    corr_genes = corr_df.index[keep_mask].tolist()

    logger.info(
        "%d/%d secreted proteins kept for signaling patterns.",
        len(corr_genes),
        len(act_new),
    )

    if len(corr_genes) == 0:
        warnings.warn(
            "No secreted proteins passed the correlation filter. "
            "Try adjusting radius or check data quality.",
            stacklevel=2,
        )
        return adata

    # Step 2: NMF
    logger.info("Step 2. NMF")

    # Prepare non-negative matrix (nneg: clip to 0)
    act_nneg = act.loc[corr_genes].clip(lower=0).values

    if _backend.is_gpu_active:
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_nmf

        _act_nneg_gpu = cp.asarray(act_nneg)

        if isinstance(k, list):
            best_k, best_sil = k[0], -1.0
            for ki in k:
                _W_gpu, _H_gpu = gpu_nmf(
                    _act_nneg_gpu, n_components=ki, seed=seed, max_iter=500
                )
                _labels = cp.asnumpy(_W_gpu.argmax(axis=1))
                _sil = (
                    silhouette_score(act_nneg, _labels)
                    if len(set(_labels)) > 1
                    else 0.0
                )
                if _sil > best_sil:
                    best_sil, best_k = _sil, ki
            k_final = best_k
            logger.info("Optimal k = %d (silhouette = %.3f)", k_final, best_sil)
        else:
            k_final = k

        _W_gpu, _H_gpu = gpu_nmf(
            _act_nneg_gpu, n_components=k_final, seed=seed, max_iter=500
        )
        W, H = cp.asnumpy(_W_gpu), cp.asnumpy(_H_gpu)
    else:
        if isinstance(k, list):
            # Select optimal k by silhouette coefficient
            best_k = k[0]
            best_sil = -1.0
            for ki in k:
                model = NMF(n_components=ki, random_state=seed, max_iter=500)
                W = model.fit_transform(act_nneg)
                labels = W.argmax(axis=1)
                if len(set(labels)) > 1:
                    sil = silhouette_score(act_nneg, labels)
                else:
                    sil = 0.0
                if sil > best_sil:
                    best_sil = sil
                    best_k = ki

            # R uses max drop in silhouette, but we use max silhouette
            k_final = best_k
            logger.info("Optimal k = %d (silhouette = %.3f)", k_final, best_sil)
        else:
            k_final = k

        model = NMF(n_components=k_final, random_state=seed, max_iter=500)
        W = model.fit_transform(act_nneg)
        H = model.components_

    # Create DataFrames matching R's naming
    factor_names = [str(i + 1) for i in range(k_final)]
    weight_W = pd.DataFrame(W, index=corr_genes, columns=factor_names)
    signal_H = pd.DataFrame(H, index=factor_names, columns=act.columns)

    secact_out[KEY_PATTERN] = {
        "ccc_SP": corr_df,
        "weight_W": weight_W,
        "signal_H": signal_H,
    }

    logger.info("NMF done: %d patterns × %d spots", k_final, signal_H.shape[1])
    return adata


def secact_pattern_genes(
    adata: ad.AnnData,
    n: int,
) -> pd.DataFrame:
    """Enumerate secreted proteins associated with pattern n.

    Equivalent to ``SecAct.signaling.pattern.gene()`` in R.

    Parameters
    ----------
    adata : AnnData
        Must have signaling pattern results.
    n : int
        Pattern number (1-based, matching R convention).

    Returns
    -------
    DataFrame of proteins most associated with pattern n, sorted by weight.
    """
    secact_out = _ensure_secact(adata)
    if KEY_PATTERN not in secact_out:
        raise ValueError("Run secact_signaling_patterns() first.")

    weight_W = secact_out[KEY_PATTERN]["weight_W"].copy()
    k = weight_W.shape[1]
    if not 1 <= n <= k:
        # n is 1-based; n=0 would silently index the last pattern
        raise ValueError(
            f"n must be between 1 and {k} (patterns are 1-based), got {n}."
        )
    n_idx = n - 1  # convert to 0-based

    # R logic: double non-target columns, keep rows where target is max
    temp = weight_W.copy()
    for col_idx in range(temp.shape[1]):
        if col_idx != n_idx:
            temp.iloc[:, col_idx] = 2 * temp.iloc[:, col_idx]

    # Keep rows where pattern n has the max value
    mask = temp.iloc[:, n_idx] == temp.max(axis=1)
    result = weight_W.loc[mask].sort_values(weight_W.columns[n_idx], ascending=False)
    return result


# ---------------------------------------------------------------------------
# 3. Signaling Velocity (spot-level ST)
# ---------------------------------------------------------------------------


def _scalar1(v: np.ndarray) -> np.ndarray:
    """Normalize vector to unit length (matches R scalar1)."""
    norm = np.sqrt(np.sum(v**2))
    if norm == 0:
        return v
    return v / norm


def _prepare_velocity_data(
    adata: ad.AnnData,
    gene: str,
    scale_factor: float,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Extract clipped activity z-scores and the gene's normalized expression.

    Returns (act, expr_row) where act has negatives clipped to 0 and
    expr_row is the gene's TPM-normalized + log2-transformed row (None if
    the gene is absent).
    """
    secact_out = _ensure_secact(adata)
    if KEY_SECRETED_PROTEIN_ACTIVITY not in secact_out:
        raise ValueError("Run secact_inference() first.")

    act = secact_out[KEY_SECRETED_PROTEIN_ACTIVITY]["zscore"].copy()
    act = act.clip(lower=0)

    return act, _expression_row(adata, gene, scale_factor)


def _build_weighted_matrix(
    gene: str,
    expr_new: pd.DataFrame,
    act_new: pd.DataFrame,
    weights: sparse.spmatrix,
    n_spots: int,
    is_gpu: bool,
) -> sparse.csr_matrix:
    """Build weighted matrix: W[i,j] = weights[i,j] * expr[gene,i] * act[gene,j].

    Only the stored entries of the sparse ``weights`` are scaled (on the GPU
    when ``is_gpu``); returns a scipy CSR matrix regardless of backend.
    """
    if gene not in expr_new.index or gene not in act_new.index:
        return sparse.csr_matrix((n_spots, n_spots))

    w = sparse.csr_matrix(weights)
    rows = np.repeat(np.arange(n_spots), np.diff(w.indptr))
    expr_gene = expr_new.loc[gene].values
    act_gene = act_new.loc[gene].values

    if is_gpu:
        import cupy as cp

        data = cp.asarray(w.data) * cp.asarray(expr_gene)[cp.asarray(rows)]
        data = cp.asnumpy(data * cp.asarray(act_gene)[cp.asarray(w.indices)])
    else:
        data = w.data * expr_gene[rows] * act_gene[w.indices]
    return sparse.csr_matrix((data, w.indices, w.indptr), shape=w.shape)


def _compute_velocity_arrows(
    weights_new: np.ndarray,
    coords: np.ndarray,
    n_spots: int,
    signal_mode: str,
) -> pd.DataFrame:
    """Compute source-to-sink velocity arrows for each spot.

    Parameters
    ----------
    weights_new : sparse or dense (n_spots, n_spots)
        Gene-weighted spatial matrix.
    coords : ndarray (n_spots, 2)
        Spot spatial coordinates.
    n_spots : int
        Number of spots.
    signal_mode : str
        "sending" or "receiving".

    Returns
    -------
    DataFrame with columns x_start, y_start, x_change, y_change,
    x_end, y_end, vec_len.
    """
    _EMPTY_COLS = [
        "x_start",
        "y_start",
        "x_change",
        "y_change",
        "x_end",
        "y_end",
        "vec_len",
    ]
    arrows = []

    # Row i of w holds spot i's outgoing (sending) or incoming (receiving) weights
    w = sparse.csr_matrix(weights_new if signal_mode == "sending" else weights_new.T)
    w.sort_indices()

    for i in range(n_spots):
        w_slice = w.data[w.indptr[i] : w.indptr[i + 1]]
        cols = w.indices[w.indptr[i] : w.indptr[i + 1]]

        vector_len = np.sum(w_slice)
        if vector_len == 0:
            continue

        neighbors_mask = w_slice > 0
        if not neighbors_mask.any():
            continue

        if signal_mode == "sending":
            neighbor_coords = coords[cols[neighbors_mask]] - coords[i]
        else:
            neighbor_coords = coords[i] - coords[cols[neighbors_mask]]
        neighbor_values = w_slice[neighbors_mask]

        # Normalize each neighbor direction to unit vector
        norms = np.sqrt(np.sum(neighbor_coords**2, axis=1, keepdims=True))
        norms[norms == 0] = 1
        neighbor_unit = neighbor_coords / norms

        # Weight by value and average
        weighted_dirs = neighbor_unit * neighbor_values[:, np.newaxis]
        avg_dir = np.mean(weighted_dirs, axis=0)
        avg_dir = _scalar1(avg_dir) * vector_len

        if signal_mode == "sending":
            x_start, y_start = coords[i, 0], coords[i, 1]
            x_end = x_start + avg_dir[0]
            y_end = y_start + avg_dir[1]
        else:
            x_end, y_end = coords[i, 0], coords[i, 1]
            x_start = x_end - avg_dir[0]
            y_start = y_end - avg_dir[1]

        arrows.append(
            {
                "x_start": x_start,
                "y_start": y_start,
                "x_change": avg_dir[0],
                "y_change": avg_dir[1],
                "x_end": x_end,
                "y_end": y_end,
                "vec_len": np.sqrt(avg_dir[0] ** 2 + avg_dir[1] ** 2),
            }
        )

    if not arrows:
        return pd.DataFrame(columns=_EMPTY_COLS)
    return pd.DataFrame(arrows)


def _normalize_arrows(arrow_df: pd.DataFrame) -> pd.DataFrame:
    """Scale arrow lengths for display (R convention: max displacement 10).

    Modifies the DataFrame in place and returns it.
    """
    if len(arrow_df) == 0:
        return arrow_df

    max_dx = max(arrow_df["x_change"].abs().max(), 1e-10)
    max_dy = max(arrow_df["y_change"].abs().max(), 1e-10)
    arrow_df["x_change"] = arrow_df["x_change"] * 10 / max_dx
    arrow_df["y_change"] = arrow_df["y_change"] * 10 / max_dy
    arrow_df["x_end"] = arrow_df["x_start"] + arrow_df["x_change"]
    arrow_df["y_end"] = arrow_df["y_start"] + arrow_df["y_change"]

    # Arrow head size: small for weak, large for strong
    arrow_df.loc[arrow_df["vec_len"] < 0.1, "vec_len"] = 0.01
    arrow_df.loc[arrow_df["vec_len"] >= 0.1, "vec_len"] = 0.08
    return arrow_df


def _compute_background_points(
    gene: str,
    signal_mode: str,
    expr_new: pd.DataFrame,
    act_new: pd.DataFrame,
    coords: np.ndarray,
    n_spots: int,
) -> pd.DataFrame:
    """Build background point values for velocity plot coloring.

    For "sending" mode, uses expression (clipped to [0, 5]).
    For "receiving" mode, uses activity z-score.
    """
    if signal_mode == "sending":
        if gene in expr_new.index:
            values = np.clip(expr_new.loc[gene].values, 0, 5)
        else:
            values = np.zeros(n_spots)
    else:
        if gene in act_new.index:
            values = act_new.loc[gene].values
        else:
            values = np.zeros(n_spots)

    return pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "value": values})


def secact_signaling_velocity(
    adata: ad.AnnData,
    gene: str,
    signal_mode: str = "receiving",
    scale_factor: float = 1e5,
    radius: float = 200.0,
    sigma: float = 100.0,
) -> dict:
    """Compute signaling velocity arrows for a secreted protein.

    Equivalent to ``SecAct.signaling.velocity.spotST()`` in R.

    The velocity direction starts from source cells producing a secreted
    protein and moves to sink cells receiving the signal. The magnitude
    represents expression × activity product.

    Parameters
    ----------
    adata : AnnData
        Must have SecAct activity results.
    gene : str
        Gene symbol of the secreted protein.
    signal_mode : str
        "receiving" or "sending".
    scale_factor : float
        TPM normalization scale factor.
    radius : float
        Spatial weight radius in micrometers.
    sigma : float
        RBF kernel sigma.

    Returns
    -------
    dict with keys:
        - 'arrows': DataFrame with x_start, y_start, x_end, y_end, vec_len
        - 'points': DataFrame with x, y, value (for background coloring)
        - 'gene': str
        - 'signal_mode': str
    """
    from spatialgpu.core.backend import get_backend as _get_backend

    # 1. Prepare data (only the requested gene's expression row)
    act, expr_row = _prepare_velocity_data(adata, gene, scale_factor)

    spot_names = adata.obs_names.tolist()
    common_spots = [s for s in spot_names if s in act.columns]
    n_spots = len(common_spots)
    act_new = act[common_spots]
    expr_new = pd.DataFrame(columns=common_spots, dtype=np.float64)
    if expr_row is not None:
        expr_new.loc[gene] = expr_row[common_spots]
    spot_idx = adata.obs_names.get_indexer(common_spots)

    # 2. Spatial weights (sparse)
    _backend = _get_backend()
    weights = cal_weights(adata, radius=radius, sigma=sigma, diag_as_zero=True)
    weights = weights[spot_idx][:, spot_idx]

    # 3. Gene-weighted matrix: W[i,j] = weights[i,j] * expr[gene,i] * act[gene,j]
    weights_new = _build_weighted_matrix(
        gene,
        expr_new,
        act_new,
        weights,
        n_spots,
        is_gpu=_backend.is_gpu_active,
    )

    # 4. Compute velocity arrows
    coords = np.column_stack(
        [
            adata.obs["coordinate_x_um"].values,
            adata.obs["coordinate_y_um"].values,
        ]
    )[spot_idx]

    arrow_df = _compute_velocity_arrows(weights_new, coords, n_spots, signal_mode)
    arrow_df = _normalize_arrows(arrow_df)

    # 5. Background points for coloring
    points_df = _compute_background_points(
        gene,
        signal_mode,
        expr_new,
        act_new,
        coords,
        n_spots,
    )

    # 6. Store and return
    secact_out = _ensure_secact(adata)
    secact_out.setdefault("velocity", {})[gene] = {
        "arrows": arrow_df,
        "points": points_df,
        "signal_mode": signal_mode,
    }

    return {
        "arrows": arrow_df,
        "points": points_df,
        "gene": gene,
        "signal_mode": signal_mode,
    }


def secact_signaling_velocity_scst(
    adata: ad.AnnData,
    sender: str,
    secreted_protein: str,
    receiver: str,
    cell_type_col: str,
    scale_factor: float = 1e5,
    radius: float = 20.0,
) -> dict:
    """Compute single-cell resolution signaling velocity arrows.

    Equivalent to ``SecAct.signaling.velocity.scST()`` in R.

    Draws arrows from each sender cell to neighbouring receiver cells
    where the sender expresses the protein (count > 0) and the receiver
    has positive signalling activity (zscore > 0).

    Parameters
    ----------
    adata : AnnData
        Must have SecAct activity results and cell type annotations.
    sender : str
        Sender cell type name.
    secreted_protein : str
        Gene symbol of the secreted protein.
    receiver : str
        Receiver cell type name.
    cell_type_col : str
        Column in ``adata.obs`` with cell type labels.
    scale_factor : float
        Deprecated and ignored; passing it warns.
        TPM normalisation scale factor. Default: 1e5.
    radius : float
        Neighbour radius in micrometers. Default: 20.

    Returns
    -------
    dict with keys:
        - 'arrows': DataFrame (x_start, y_start, x_end, y_end, vec_len)
        - 'cell_types': DataFrame (x, y, cell_type) for all cells
        - 'sender', 'receiver', 'secreted_protein': str
    """
    warn_ignored("secact_signaling_velocity_scst", "scale_factor", scale_factor, 1e5)
    secact_out = _ensure_secact(adata)
    if KEY_SECRETED_PROTEIN_ACTIVITY not in secact_out:
        raise ValueError("Run secact_inference() first.")

    act = secact_out[KEY_SECRETED_PROTEIN_ACTIVITY]["zscore"].copy()
    act = act.clip(lower=0)

    expr_row = _expression_row(adata, secreted_protein)

    coords = np.column_stack(
        [adata.obs["coordinate_x_um"].values, adata.obs["coordinate_y_um"].values]
    )
    cell_types = adata.obs[cell_type_col].values

    sender_mask = cell_types == sender
    receiver_mask = cell_types == receiver
    sender_idx = np.where(sender_mask)[0]
    receiver_idx = np.where(receiver_mask)[0]

    empty_arrows = pd.DataFrame(
        columns=["x_start", "y_start", "x_end", "y_end", "vec_len"]
    )

    if (
        len(sender_idx) == 0
        or len(receiver_idx) == 0
        or expr_row is None
        or secreted_protein not in act.index
    ):
        arrows = empty_arrows
    else:
        # Vectorised: query sender coords against receiver coords
        sender_tree = KDTree(coords[sender_idx])
        receiver_tree = KDTree(coords[receiver_idx])
        pairs_sr = sender_tree.query_ball_tree(receiver_tree, r=radius)

        # Build index arrays
        s_list, r_list = [], []
        for si, receivers in enumerate(pairs_sr):
            if receivers:
                s_list.extend([si] * len(receivers))
                r_list.extend(receivers)

        if not s_list:
            arrows = empty_arrows
        else:
            s_arr = np.array(s_list)  # indices into sender_idx
            r_arr = np.array(r_list)  # indices into receiver_idx

            # Map to global cell indices
            s_global = sender_idx[s_arr]
            r_global = receiver_idx[r_arr]

            # Vectorised expression / activity check
            cell_names = adata.obs_names
            expr_vals = expr_row.loc[cell_names[s_global]].values
            act_vals = act.loc[secreted_protein, cell_names[r_global]].values
            valid = (expr_vals > 0) & (act_vals > 0)

            if valid.sum() == 0:
                arrows = empty_arrows
            else:
                s_valid = s_global[valid]
                r_valid = r_global[valid]
                arrows = pd.DataFrame(
                    {
                        "x_start": coords[s_valid, 0],
                        "y_start": coords[s_valid, 1],
                        "x_end": coords[r_valid, 0],
                        "y_end": coords[r_valid, 1],
                        "vec_len": 1.0,
                    }
                )

    # Cell type DataFrame for plotting (collapse non-sender/receiver to "Other")
    ct_display = np.array(
        [ct if ct in (sender, receiver) else "Other" for ct in cell_types]
    )
    cell_df = pd.DataFrame(
        {"x": coords[:, 0], "y": coords[:, 1], "cell_type": ct_display}
    )

    result = {
        "arrows": arrows,
        "cell_types": cell_df,
        "sender": sender,
        "receiver": receiver,
        "secreted_protein": secreted_protein,
    }

    # Store in adata
    secact_out.setdefault("velocity_scst", {})[
        f"{sender}_{secreted_protein}_{receiver}"
    ] = result

    return result


# ---------------------------------------------------------------------------
# 4. Spatial Cell-Cell Communication (scST)
# ---------------------------------------------------------------------------


def _ccc_filter_key(radius: float, scale_factor: float, spots: list[str]) -> dict:
    """What the CCC Spearman filter was computed from (stored with ccc_SP)."""
    import hashlib

    digest = hashlib.sha1("\x1f".join(map(str, spots)).encode()).hexdigest()
    return {
        "radius": float(radius),
        "scale_factor": float(scale_factor),
        "cells_sha1": digest,
    }


def secact_spatial_ccc(
    adata: ad.AnnData,
    cell_type_col: str,
    scale_factor: float = 1000.0,
    radius: float = 20.0,
    ratio_cutoff: float = 0.2,
    padj_cutoff: float = 0.01,
    n_background: int = 1000,
    seed: int = 123,
    n_jobs: int = 1,
) -> ad.AnnData:
    """Compute spatial cell-cell communication mediated by secreted proteins.

    Equivalent to ``SecAct.CCC.scST()`` in R.

    For each cell-type pair, tests whether neighboring cells communicate
    via secreted proteins (expression × activity > 0) more than expected
    by a permutation background.

    Secreted proteins are first filtered by a Spearman correlation of
    activity with the *sum* of neighbors' expression (binary adjacency, as in
    R), so cells with more neighbors get larger aggregated values. The
    filter is stored in ``ccc_SP`` and, as in R, reused by later calls, but
    only when radius, scale_factor and the cell set are unchanged
    (``ccc_SP_key``).

    Parameters
    ----------
    adata : AnnData
        Must have SecAct activity results and cell type annotations.
    cell_type_col : str
        Column in adata.obs containing cell type labels.
    scale_factor : float
        TPM normalization scale factor. Default: 1000.
    radius : float
        Neighbor radius in micrometers. Default: 20.
    ratio_cutoff : float
        Minimum ratio of communicating pairs. Default: 0.2.
    padj_cutoff : float
        BH-adjusted p-value cutoff. Default: 0.01.
    n_background : int
        Number of background permutations. Default: 1000.
    seed : int
        Random seed. Default: 123.
    n_jobs : int
        Deprecated and ignored; passing it warns.
        Number of parallel jobs. Default: 1.

    Returns
    -------
    AnnData with CCC results in adata.uns['spacet']['SecAct_output']
    """
    warn_ignored("secact_spatial_ccc", "n_jobs", n_jobs, 1)
    secact_out = _ensure_secact(adata)
    if KEY_SECRETED_PROTEIN_ACTIVITY not in secact_out:
        raise ValueError("Run secact_inference() first.")

    act = secact_out[KEY_SECRETED_PROTEIN_ACTIVITY]["zscore"].copy()
    act = act.clip(lower=0)

    # Expression
    expr = _prepare_expression(adata, scale_factor, act.index)

    # Neighbor graph via KDTree
    logger.info("Step 1. Filtering")
    coords = np.column_stack(
        [adata.obs["coordinate_x_um"].values, adata.obs["coordinate_y_um"].values]
    )
    tree = KDTree(coords)
    pairs = tree.query_pairs(r=radius)

    cell_names = adata.obs_names.tolist()
    cell_types_all = np.array(adata.obs[cell_type_col].values, dtype=str)

    # Binary adjacency
    common_spots = [s for s in cell_names if s in act.columns and s in expr.columns]
    # Remap cell_types to common_spots order (use dict for O(1) lookup)
    name_to_idx = {name: i for i, name in enumerate(cell_names)}
    common_idx = np.array([name_to_idx[s] for s in common_spots], dtype=np.intp)
    cell_types = cell_types_all[common_idx]
    act_new = act[common_spots]
    expr_new = expr[common_spots]
    n_cells = len(common_spots)

    # Remap original indices to common_spots indices
    orig_to_new = {
        name_to_idx[name]: new_idx for new_idx, name in enumerate(common_spots)
    }

    # Build neighbor pair lists remapped to common_spots indices
    i_list, j_list = [], []
    for a, b in pairs:
        if a in orig_to_new and b in orig_to_new:
            na, nb = orig_to_new[a], orig_to_new[b]
            i_list.extend([na, nb])
            j_list.extend([nb, na])
    i_arr = np.array(i_list, dtype=int)
    j_arr = np.array(j_list, dtype=int)

    # Neighbor-aggregated expression for SP filtering
    adj = sparse.csr_matrix(
        (np.ones(len(i_arr)), (i_arr, j_arr)),
        shape=(n_cells, n_cells),
    )

    expr_new_aggr = pd.DataFrame(
        expr_new.values @ adj,
        index=expr_new.index,
        columns=common_spots,
    )

    # Filter SPs by Spearman correlation. As in R, a stored ccc_SP is reused,
    # but only if it was computed from the same radius, scale and cells.
    filter_key = _ccc_filter_key(radius, scale_factor, common_spots)
    if (
        secact_out.get("ccc_SP") is not None
        and secact_out.get("ccc_SP_key") == filter_key
    ):
        corr_df = secact_out["ccc_SP"]
    else:
        corr_df = _sp_correlation_filter(act_new, expr_new_aggr)

    keep_mask = ~corr_df["r"].isna() & (corr_df["r"] > 0.05) & (corr_df["padj"] < 0.01)
    corr_genes = corr_df.index[keep_mask].tolist()

    logger.info("%d/%d secreted proteins kept for CCC.", len(corr_genes), len(act_new))

    # Step 2: CCC for each cell-type pair
    logger.info("Step 2. CCC")

    unique_types = sorted(set(cell_types))
    cell_groups = {ct: np.where(cell_types == ct)[0] for ct in unique_types}

    # Generate unique cell-type pairs (ct1 > ct2 alphabetically)
    ct_pairs = []
    for ct1 in unique_types:
        for ct2 in unique_types:
            if ct1 > ct2:
                ct_pairs.append((ct1, ct2))

    rng = np.random.RandomState(seed)
    ccc_results = []

    for ct1, ct2 in ct_pairs:
        cells1 = cell_groups[ct1]
        cells2 = cell_groups[ct2]

        # Neighboring pairs of this type
        pair_mask = np.isin(i_arr, cells1) & np.isin(j_arr, cells2)
        pair_i = i_arr[pair_mask]
        pair_j = j_arr[pair_mask]
        n_neighbor = len(pair_i)

        if n_neighbor == 0:
            continue

        # Skip if too few cells neighbor
        unique_i = len(set(pair_i))
        unique_j = len(set(pair_j))
        if unique_i / len(cells1) < 0.05 and unique_j / len(cells2) < 0.05:
            continue

        # Background pairs
        bg_i = rng.choice(cells1, n_neighbor * n_background, replace=True)
        bg_j = rng.choice(cells2, n_neighbor * n_background, replace=True)

        for sp in corr_genes:
            if sp not in expr_new.index or sp not in act_new.index:
                continue

            exp_sp = expr_new.loc[sp].values
            act_sp = act_new.loc[sp].values

            # Both directions: exp(sender) * act(receiver)
            directions = (
                (ct1, ct2, cells1, cells2, pair_i, pair_j, bg_i, bg_j),
                (ct2, ct1, cells2, cells1, pair_j, pair_i, bg_j, bg_i),
            )
            for sender, receiver, c_s, c_r, p_s, p_r, b_s, b_r in directions:
                ccc_vec = exp_sp[p_s] * act_sp[p_r]
                n_comm = np.sum(ccc_vec > 0)
                pos_ratio = n_comm / n_neighbor
                if pos_ratio <= ratio_cutoff:
                    continue

                ccc_raw = np.mean(ccc_vec)
                bg_vec = exp_sp[b_s] * act_sp[b_r]
                bg_means = bg_vec.reshape(n_background, n_neighbor).mean(axis=1)
                pv = (np.sum(bg_means >= ccc_raw) + 1) / (n_background + 1)

                ccc_results.append(
                    {
                        "sender": sender,
                        "secretedProtein": sp,
                        "receiver": receiver,
                        "sender_count": len(c_s),
                        "receiver_count": len(c_r),
                        "neighboringCellPairs": n_neighbor,
                        "communicatingCellPairs": int(n_comm),
                        "ratio": pos_ratio,
                        "pv": pv,
                    }
                )

    if ccc_results:
        ccc_df = pd.DataFrame(ccc_results)
        # BH correction
        from statsmodels.stats.multitest import multipletests

        _, pv_adj, _, _ = multipletests(ccc_df["pv"].values, method="fdr_bh")
        ccc_df["pv_adj"] = pv_adj
        ccc_df = ccc_df[ccc_df["pv_adj"] < padj_cutoff]
        ccc_df = ccc_df.sort_values("pv_adj")
    else:
        ccc_df = pd.DataFrame()

    secact_out["ccc_SP"] = corr_df
    secact_out["ccc_SP_key"] = filter_key
    secact_out["SecretedProteinCCC"] = ccc_df

    logger.info("CCC done: %d significant interactions.", len(ccc_df))
    return adata


# ---------------------------------------------------------------------------
# 5. Cox Proportional Hazards Regression
# ---------------------------------------------------------------------------


def secact_coxph_regression(
    activity_matrix: pd.DataFrame,
    survival_data: pd.DataFrame,
) -> pd.DataFrame:
    """Cox proportional hazards regression for secreted protein risk scores.

    Equivalent to ``SecAct.coxph.regression()`` in R.

    Parameters
    ----------
    activity_matrix : DataFrame
        Secreted protein activity matrix (proteins × samples).
    survival_data : DataFrame
        Must have columns 'Time' and 'Event' (0/1), indexed by sample ID.

    Returns
    -------
    DataFrame with columns 'risk_score_z' and 'p_value', indexed by protein.
    Samples with a missing activity are dropped per protein (R's na.omit);
    proteins whose fit does not converge (e.g. constant activity) get NaN
    and are named in a warning. Other errors are raised.
    """
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError

    missing_cols = {"Time", "Event"} - set(survival_data.columns)
    if missing_cols:
        raise ValueError(
            f"survival_data is missing column(s) {sorted(missing_cols)}; "
            "it needs 'Time' and 'Event'."
        )

    # Transpose: R does t(mat) → samples × proteins
    mat = activity_matrix.T

    # Intersect samples
    common = mat.index.intersection(survival_data.index)
    if len(common) == 0:
        raise ValueError(
            "No overlapping sample IDs between activity and survival data."
        )

    X = survival_data.loc[common]
    Y = mat.loc[common]

    results = []
    not_fitted = []
    for protein in Y.columns:
        comb = X[["Time", "Event"]].copy()
        comb["Act"] = Y[protein].values
        comb = comb.dropna(subset=["Act"])

        try:
            cph = CoxPHFitter()
            cph.fit(comb, duration_col="Time", event_col="Event")
            z = cph.summary.loc["Act", "z"]
            p = cph.summary.loc["Act", "p"]
            results.append({"protein": protein, "risk_score_z": z, "p_value": p})
        except (ConvergenceError, np.linalg.LinAlgError):
            not_fitted.append(protein)
            results.append(
                {"protein": protein, "risk_score_z": np.nan, "p_value": np.nan}
            )

    if not_fitted:
        warnings.warn(
            f"Cox fit did not converge for {len(not_fitted)} protein(s), set to "
            f"NaN: {not_fitted[:10]}{' ...' if len(not_fitted) > 10 else ''}",
            UserWarning,
            stacklevel=2,
        )

    return pd.DataFrame(results).set_index("protein")


# ---------------------------------------------------------------------------
# 6. Survival Plot Data (Kaplan-Meier)
# ---------------------------------------------------------------------------


def secact_survival_data(
    activity_matrix: pd.DataFrame,
    survival_data: pd.DataFrame,
    protein: str,
    cutoff: str = "median",
) -> dict:
    """Prepare Kaplan-Meier survival data for a secreted protein.

    Parameters
    ----------
    activity_matrix : DataFrame
        Secreted protein activity matrix (proteins × samples).
    survival_data : DataFrame
        Must have columns 'Time' and 'Event'.
    protein : str
        Protein name.
    cutoff : str
        How to split groups: "median" or "tertile".

    Returns
    -------
    dict with 'high' and 'low' DataFrames (Time, Event columns),
    and 'logrank_p' (log-rank test p-value).
    """
    mat = activity_matrix.T
    common = mat.index.intersection(survival_data.index)

    # Samples without an activity value belong to neither group (NaN >= t is
    # False, so they would otherwise fall into "low")
    values = mat.loc[common, protein].dropna()
    surv = survival_data.loc[values.index, ["Time", "Event"]].copy()

    if cutoff == "median":
        threshold = values.median()
        high_mask = values >= threshold
    elif cutoff == "tertile":
        q33 = values.quantile(1 / 3)
        q66 = values.quantile(2 / 3)
        high_mask = values >= q66
        surv = surv.loc[high_mask | (values <= q33)]
        high_mask = values.loc[surv.index] >= q66
    else:
        raise ValueError(f"cutoff must be 'median' or 'tertile', got '{cutoff}'")

    high_group = surv.loc[high_mask]
    low_group = surv.loc[~high_mask]

    # Log-rank test
    from lifelines.statistics import logrank_test

    lr = logrank_test(
        high_group["Time"],
        low_group["Time"],
        event_observed_A=high_group["Event"],
        event_observed_B=low_group["Event"],
    )

    return {
        "high": high_group,
        "low": low_group,
        "logrank_p": lr.p_value,
        "protein": protein,
    }
