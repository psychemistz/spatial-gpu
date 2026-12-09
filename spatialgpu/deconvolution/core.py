"""Core SpaCET deconvolution algorithm.

Two-stage hierarchical cell type deconvolution:
  Stage 1: Malignant cell fraction inference (inferMal_cor)
  Stage 2: Non-malignant cell type deconvolution (SpatialDeconv)

Reference: Ru et al., Nature Communications 14, 568 (2023)
"""

from __future__ import annotations

import copy
import logging
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import sparse, stats

from spatialgpu.core.array_utils import filter_zero_genes, to_dense_float64
from spatialgpu.deconvolution._keys import (
    KEY_DECONV,
    KEY_MALPROP,
    KEY_MALREF,
    KEY_MALRES,
    KEY_PROPMAT,
    KEY_PROPMAT_COLS,
    KEY_REF,
    LABEL_MACROPHAGE_OTHER,
    LABEL_MALIGNANT,
    LABEL_UNIDENTIFIABLE,
    OBSM_SPACET_PROPMAT,
    UNS_SPACET,
)
from spatialgpu.deconvolution.reference import (
    ensure_human_genes,
    get_cancer_signature,
    load_comb_ref,
    load_ref_normal_lihc,
    signature_candidates,
)

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)

# Threshold for switching between small-dataset clustering and large-dataset
# direct-correlation approaches in malignant cell inference
LARGE_DATASET_THRESHOLD = 20000

# Number of spots per chunk for large-dataset processing
CHUNK_SIZE = 5000

# Slack kept below the remaining (non-malignant / parent) fraction: the sum
# of the solved fractions is at most theta_sum = remaining - THETA_SUM_SLACK
# and at least remaining - PP_MIN_SLACK (as in R's SpaCET)
THETA_SUM_SLACK = 1e-5
PP_MIN_SLACK = 2e-5

# Spots whose theta_sum is at most this are not solved: the fraction is split
# evenly across the cell types (see _degenerate_props)
DEGENERATE_THETA_SUM = 0.01


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def deconvolution(
    adata: ad.AnnData,
    cancer_type: str,
    signature_type: str | None = None,
    adjacent_normal: bool = False,
    n_jobs: int = 1,
    solver: str = "auto",
) -> ad.AnnData:
    """Two-stage hierarchical cell type deconvolution.

    Equivalent to SpaCET.deconvolution() in R.

    Parameters
    ----------
    adata : AnnData
        Spatial transcriptomics data. X should be raw counts (genes x spots
        stored as adata.X with obs=spots, var=genes).
    cancer_type : str
        Cancer type code (e.g., 'BRCA', 'LIHC', 'CRC', 'PANCAN').
    signature_type : str or None
        Force signature type: 'CNA', 'expr', or 'seq_depth'. None for auto.
    adjacent_normal : bool
        If True, skip malignant cell inference (for normal tissue).
    n_jobs : int
        Number of parallel jobs.
    solver : str
        Optimization solver for constrained deconvolution.
        "auto" (default): NNLS for Level 1; Level 2 QP solved exactly by a
        batched interior-point method (same results on CPU and GPU).
        "r_compat": R's constrOptim for all levels (reproduces R, slower;
        always runs on CPU). Its Nelder-Mead search can stop short of the
        optimum, so Level-2 fractions may differ from "auto" by ~0.1.
        "fast": NNLS/trust-constr for all levels (fastest).

    Returns
    -------
    AnnData with results in:
        adata.obsm['spacet_propMat'] : cell fraction matrix (spots x cell_types)
        adata.uns['spacet'] : dict with malRes, Ref, etc.
    """
    prop_mat, mal_res, ref = _deconvolution_python(
        adata, cancer_type, signature_type, adjacent_normal, n_jobs, solver=solver
    )

    # Store results in AnnData
    adata.obsm[OBSM_SPACET_PROPMAT] = prop_mat.T.reindex(adata.obs_names).values
    adata.uns[UNS_SPACET] = {
        KEY_DECONV: {
            KEY_PROPMAT: prop_mat,
            KEY_MALRES: mal_res,
        },
        KEY_PROPMAT_COLS: list(prop_mat.index),
    }

    # Store the reference actually used (e.g. with the normal-liver profiles
    # for LIHC/CHOL) for deconvolution_malignant and CCI. Deep copy: the
    # loaded reference is lru_cached, so storing it would let in-place edits
    # of adata.uns change every later run in the process.
    adata.uns[UNS_SPACET][KEY_DECONV][KEY_REF] = copy.deepcopy(ref)

    return adata


def _deconvolution_python(
    adata: ad.AnnData,
    cancer_type: str,
    signature_type: str | None = None,
    adjacent_normal: bool = False,
    n_jobs: int = 1,
    solver: str = "auto",
) -> tuple[pd.DataFrame, dict, dict]:
    """Full deconvolution pipeline; returns (propMat, malRes, reference used)."""
    counts = _get_counts_genes_by_spots(adata)
    gene_names = np.array(adata.var_names)
    spot_names = np.array(adata.obs_names)

    # Filter zero-sum genes
    counts, gene_names = filter_zero_genes(counts, gene_names)

    # Mouse-to-human gene conversion
    counts, gene_names = ensure_human_genes(adata, counts, gene_names)

    # Load reference
    ref = load_comb_ref()

    if cancer_type in ("LIHC", "CHOL"):
        ref_normal = load_ref_normal_lihc()
        ref = _merge_references(ref, ref_normal)

    n_spots = counts.shape[1]
    if n_spots > LARGE_DATASET_THRESHOLD:
        ref_genes = set(ref["refProfiles"].index)
        keep_mask = np.array([g in ref_genes for g in gene_names])
        counts = counts[keep_mask]
        gene_names = gene_names[keep_mask]

    # Stage 1
    if adjacent_normal:
        logger.info("Stage 1. Infer malignant cell fraction (skip).")
        mal_prop = pd.Series(0.0, index=spot_names)
        mal_res = {KEY_MALREF: None, KEY_MALPROP: mal_prop}
    else:
        logger.info("Stage 1. Infer malignant cell fraction.")
        mal_res = _infer_mal_cor(
            counts, gene_names, spot_names, cancer_type, signature_type
        )

    # Stage 2
    logger.info("Stage 2. Hierarchically deconvolve non-malignant cell fraction.")

    if n_spots <= LARGE_DATASET_THRESHOLD:
        prop_mat = _spatial_deconv(
            ST=counts,
            gene_names=gene_names,
            spot_names=spot_names,
            ref=ref,
            mal_prop=mal_res[KEY_MALPROP],
            mal_ref=mal_res[KEY_MALREF],
            mode="standard",
            n_jobs=n_jobs,
            solver=solver,
        )
    else:
        chunk_size = CHUNK_SIZE
        n_chunks = int(np.ceil(n_spots / chunk_size))
        prop_mats = []
        for i in range(n_chunks):
            logger.info(f"Processing {i + 1}/{n_chunks}")
            start = i * chunk_size
            end = min((i + 1) * chunk_size, n_spots)
            prop_sub = _spatial_deconv(
                ST=counts[:, start:end],
                gene_names=gene_names,
                spot_names=spot_names[start:end],
                ref=ref,
                mal_prop=mal_res[KEY_MALPROP].iloc[start:end],
                mal_ref=mal_res[KEY_MALREF],
                mode="standard",
                n_jobs=n_jobs,
                solver=solver,
            )
            prop_mats.append(prop_sub)
        prop_mat = pd.concat(prop_mats, axis=1)

    return prop_mat, mal_res, ref


# ---------------------------------------------------------------------------
# corMat: Correlation with p-values (matches psych::corr.test)
# ---------------------------------------------------------------------------


def cormat(
    X: np.ndarray,
    Y: np.ndarray,
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute correlation between columns of X and columns of Y.

    Equivalent to SpaCET's corMat() function.
    X and Y are (genes x samples) matrices. Correlates each column of X
    with each column of Y (row-wise, i.e., across genes).

    Parameters
    ----------
    X : np.ndarray
        Matrix (n_genes x n_samples).
    Y : np.ndarray
        Matrix (n_genes x n_features), typically a single-column signature.
    method : str
        'pearson' or 'spearman'.

    Returns
    -------
    pd.DataFrame with columns: cor_r, cor_p, cor_padj
        One row per sample (column of X).
    """
    from spatialgpu.core.backend import get_backend

    backend = get_backend()
    if backend.is_gpu_active:
        return _cormat_gpu(X, Y, method)

    from statsmodels.stats.multitest import multipletests

    n_features = Y.shape[1] if Y.ndim > 1 else 1
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    n_obs = X.shape[0]

    # Prepare X data once (rank for Spearman, raw for Pearson)
    if method == "spearman":
        from scipy.stats import rankdata

        X_prep = np.apply_along_axis(rankdata, 0, X)
    elif method == "pearson":
        X_prep = X
    else:
        raise ValueError(f"method must be 'pearson' or 'spearman', got '{method}'")

    X_centered = X_prep - X_prep.mean(axis=0, keepdims=True)
    std_x = np.sqrt((X_centered**2).sum(axis=0))

    results = []
    for j in range(n_features):
        y_col = Y[:, j]
        if method == "spearman":
            from scipy.stats import rankdata as _rd

            y_prep = _rd(y_col)
        else:
            y_prep = y_col

        y_centered = y_prep - y_prep.mean()
        cov_xy = (X_centered * y_centered[:, None]).sum(axis=0)
        std_y = np.sqrt((y_centered**2).sum())
        denom = std_x * std_y
        denom[denom == 0] = 1.0
        rs = cov_xy / denom
        t_stat = rs * np.sqrt((n_obs - 2) / (1 - rs**2 + 1e-300))
        ps = 2 * stats.t.sf(np.abs(t_stat), df=n_obs - 2)
        results.append((rs, ps))

    cor_r = np.round(results[0][0], 3)
    cor_p = np.array([float(f"{p:.3g}") for p in results[0][1]])

    # BH adjustment
    _, cor_padj, _, _ = multipletests(cor_p, method="fdr_bh")

    return pd.DataFrame({"cor_r": cor_r, "cor_p": cor_p, "cor_padj": cor_padj})


def _cormat_gpu(
    X: np.ndarray,
    Y: np.ndarray,
    method: str,
) -> pd.DataFrame:
    """GPU-accelerated version of cormat()."""
    import cupy as cp
    from statsmodels.stats.multitest import multipletests

    from spatialgpu.core.gpu_ops import gpu_cormat

    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    X_gpu = cp.asarray(X, dtype=np.float64)
    Y_gpu = cp.asarray(Y, dtype=np.float64)

    rs_gpu, ps_gpu = gpu_cormat(X_gpu, Y_gpu, method=method)

    cor_r = np.round(cp.asnumpy(rs_gpu), 3)
    cor_p_raw = cp.asnumpy(ps_gpu)
    cor_p = np.array([float(f"{p:.3g}") for p in cor_p_raw])

    _, cor_padj, _, _ = multipletests(cor_p, method="fdr_bh")

    return pd.DataFrame({"cor_r": cor_r, "cor_p": cor_p, "cor_padj": cor_padj})


# ---------------------------------------------------------------------------
# Stage 1: Malignant cell inference
# ---------------------------------------------------------------------------


def _infer_mal_cor(
    counts: sparse.spmatrix | np.ndarray,
    gene_names: np.ndarray,
    spot_names: np.ndarray,
    cancer_type: str,
    signature_type: str | None,
) -> dict[str, Any]:
    """Infer malignant cell fraction per spot.

    Equivalent to SpaCET's inferMal_cor() function.
    """
    n_spots = counts.shape[1]

    # Sequencing depth (genes detected per spot)
    if sparse.issparse(counts):
        seq_depth = np.asarray((counts > 0).sum(axis=0)).ravel()
    else:
        seq_depth = (counts > 0).sum(axis=0)
    seq_depth_series = pd.Series(seq_depth, index=spot_names)

    # CPM normalize, log2, center
    centered = _cpm_log2_center(counts)

    if n_spots < LARGE_DATASET_THRESHOLD:
        return _infer_mal_small(
            counts,
            centered,
            gene_names,
            spot_names,
            seq_depth_series,
            cancer_type,
            signature_type,
        )
    else:
        return _infer_mal_large(
            counts,
            centered,
            gene_names,
            spot_names,
            seq_depth_series,
            cancer_type,
        )


def _cpm_log2(counts: sparse.spmatrix | np.ndarray) -> sparse.spmatrix | np.ndarray:
    """CPM normalize and log2(x+1) transform.  Preserves sparsity.

    Returns CSC sparse or dense (genes x spots) depending on input.
    """
    if sparse.issparse(counts):
        col_sums = np.asarray(counts.sum(axis=0)).ravel()
        csc = sparse.csc_matrix(counts, dtype=np.float64)
        col_sums_safe = np.maximum(col_sums, 1.0)
        col_idx = np.repeat(np.arange(csc.shape[1]), np.diff(csc.indptr))
        csc.data = csc.data / col_sums_safe[col_idx] * 1e6
        csc.data = np.log2(csc.data + 1)
        return csc
    else:
        counts = counts.astype(np.float64)
        col_sums = counts.sum(axis=0)
        mat = counts / col_sums[np.newaxis, :] * 1e6
        mat = np.nan_to_num(mat)
        mat = np.log2(mat + 1)
        return mat


def _cpm_log2_center(counts: sparse.spmatrix | np.ndarray) -> np.ndarray:
    """CPM normalize, log2(x+1) transform, center by row means.

    Returns dense matrix (genes x spots).
    """
    mat = to_dense_float64(_cpm_log2(counts))
    row_means = mat.mean(axis=1, keepdims=True)
    mat -= row_means
    return mat


def _infer_mal_small(
    counts: sparse.spmatrix | np.ndarray,
    centered: np.ndarray,
    gene_names: np.ndarray,
    spot_names: np.ndarray,
    seq_depth: pd.Series,
    cancer_type: str,
    signature_type: str | None,
) -> dict[str, Any]:
    """Malignant inference for datasets with < 20,000 spots."""
    from spatialgpu.deconvolution.mudan import mudan_cluster

    n_spots = centered.shape[1]

    # Step 1: Clustering using MUDAN normalization (matching R exactly)
    logger.info("Stage 1 - Step 1. Clustering.")

    # Full MUDAN pipeline: normalizeVariance + PCA + ward.D + silhouette
    clustering_raw, ods, gsf = mudan_cluster(counts, n_pcs=30, gam_k=5, alpha=0.05)
    clustering = pd.Series(clustering_raw.values, index=spot_names)

    # Step 2: Find tumor clusters
    logger.info("Stage 1 - Step 2. Find tumor clusters.")

    mal_flag = False
    stat_df = None
    sig_type_used = None
    sig_ct_used = None

    if signature_type is None:
        tried: list[str] = []
        for cna_expr, ct in signature_candidates(cancer_type):
            try:
                _, sig = get_cancer_signature(ct, cna_expr)
            except ValueError:
                continue

            # Intersect genes
            olp = np.intersect1d(gene_names, sig.index)
            if len(olp) == 0:
                continue

            gene_idx = np.array([np.where(gene_names == g)[0][0] for g in olp])
            sig_vals = sig.reindex(olp).values.reshape(-1, 1)
            X_sub = centered[gene_idx, :]

            cor_sig = cormat(X_sub, sig_vals)
            cor_sig.index = spot_names

            stat_df = _compute_cluster_stats(cor_sig, clustering, seq_depth)
            tried.append(f"{cna_expr}/{ct}: {_depth_only_failures(stat_df)}")

            if stat_df["clusterMal"].any():
                logger.info(f"                  > Use {cna_expr} signature: {ct}.")
                mal_flag = True
                sig_type_used = cna_expr
                sig_ct_used = ct
                break

        if not mal_flag:
            # As R, fall back to the top 5% of spots by detected genes, but say
            # so: malignant fractions from this fallback can be badly wrong
            warnings.warn(
                "Stage 1 found no tumour cluster with any cancer signature "
                f"({'; '.join(tried) or 'none available'}); falling back to "
                "the sequencing-depth signature (top 5% of spots by detected "
                "genes). Malignant fractions may be unreliable.",
                UserWarning,
                stacklevel=5,  # the caller of deconvolution()
            )

    elif signature_type == "seq_depth":
        mal_flag = False
    else:
        _, sig = get_cancer_signature(cancer_type, signature_type)
        olp = np.intersect1d(gene_names, sig.index)
        gene_idx = np.array([np.where(gene_names == g)[0][0] for g in olp])
        sig_vals = sig.reindex(olp).values.reshape(-1, 1)
        X_sub = centered[gene_idx, :]
        cor_sig = cormat(X_sub, sig_vals)
        cor_sig.index = spot_names

        stat_df = _compute_cluster_stats(cor_sig, clustering, seq_depth)
        if stat_df["clusterMal"].any():
            mal_flag = True
            sig_type_used = signature_type
            sig_ct_used = cancer_type
        else:
            raise ValueError("No malignant cells detected in this tumor ST data set.")

    # Step 3: Infer malignant cells
    logger.info("Stage 1 - Step 3. Infer malignant cells.")
    top5p = max(1, round(n_spots * 0.05))

    if mal_flag:
        # Select spots in malignant clusters with positive correlation
        mal_clusters = stat_df.index[stat_df["clusterMal"]]
        spot_mal_mask = clustering.isin(mal_clusters) & (cor_sig["cor_r"].values > 0)
        spot_mal = spot_names[spot_mal_mask.values]
    else:
        # Fallback: top 5% by sequencing depth
        sorted_depth = seq_depth.sort_values(ascending=False)
        spot_mal = sorted_depth.index[:top5p].values
        sig_type_used = "seq_depth"
        sig_ct_used = "current_sample"
        logger.info(
            f"                  > Use {sig_type_used} signature: {sig_ct_used}."
        )

    # Compute malignant reference (CPM of malignant spots)
    # First position of each name (as np.where(...)[0][0]), in one pass
    first_pos = {s: i for i, s in reversed(list(enumerate(spot_names)))}
    spot_mal_idx = np.array([first_pos[s] for s in spot_mal])
    mal_ref = _compute_mal_ref(counts, gene_names, spot_mal_idx)

    # Compute signature from centered expression of malignant spots
    sig_from_mal = centered[:, spot_mal_idx].mean(axis=1).reshape(-1, 1)

    # Correlate all spots with malignant signature
    cor_sig_mal = cormat(centered, sig_from_mal)
    cor_sig_mal.index = spot_names

    mal_prop = cor_sig_mal["cor_r"].values.copy()

    # Clip to 5th-95th percentile, normalize to [0, 1]
    sorted_prop = np.sort(mal_prop)
    p5 = sorted_prop[top5p - 1]  # 0-indexed
    p95 = sorted_prop[len(sorted_prop) - top5p]

    mal_prop = np.clip(mal_prop, p5, p95)
    if (mal_prop.max() - mal_prop.min()) > 0:
        mal_prop = (mal_prop - mal_prop.min()) / (mal_prop.max() - mal_prop.min())
    else:
        mal_prop = np.zeros_like(mal_prop)

    mal_prop = pd.Series(mal_prop, index=spot_names)

    return {
        "sig": (sig_type_used, sig_ct_used),
        "stat_df": stat_df,
        KEY_MALREF: mal_ref,
        KEY_MALPROP: mal_prop,
    }


def _infer_mal_large(
    counts: sparse.spmatrix | np.ndarray,
    centered: np.ndarray,
    gene_names: np.ndarray,
    spot_names: np.ndarray,
    seq_depth: pd.Series,
    cancer_type: str,
) -> dict[str, Any]:
    """Malignant inference for datasets with > 20,000 spots.

    Two-round CNA correlation approach.
    """
    # First round: correlate with CNA signature
    _, sig = get_cancer_signature(cancer_type, "CNA")
    olp = np.intersect1d(gene_names, sig.index)
    gene_idx = np.array([np.where(gene_names == g)[0][0] for g in olp])
    sig_vals = sig.reindex(olp).values.reshape(-1, 1)

    mal_prop = _chunked_correlation(centered[gene_idx], sig_vals, spot_names)

    # Clip (use top 100, not 5%)
    top5p = 100
    sorted_prop = np.sort(mal_prop)
    p5 = sorted_prop[top5p - 1]
    p95 = sorted_prop[len(sorted_prop) - top5p]

    mal_prop = np.clip(mal_prop, p5, p95)
    mal_prop = (mal_prop - mal_prop.min()) / (mal_prop.max() - mal_prop.min())

    # Second round: use top spots as reference
    spot_mal_idx = np.where(mal_prop >= 1.0)[0]
    sig_from_mal = centered[:, spot_mal_idx].mean(axis=1).reshape(-1, 1)

    mal_prop = _chunked_correlation(centered, sig_from_mal, spot_names)

    # Clip again
    sorted_prop = np.sort(mal_prop)
    p5 = sorted_prop[top5p - 1]
    p95 = sorted_prop[len(sorted_prop) - top5p]

    mal_prop = np.clip(mal_prop, p5, p95)
    mal_prop = (mal_prop - mal_prop.min()) / (mal_prop.max() - mal_prop.min())

    # Malignant reference from top spots
    top_idx = np.where(mal_prop >= 1.0)[0]
    mal_ref = _compute_mal_ref(counts, gene_names, top_idx)

    mal_prop = pd.Series(mal_prop, index=spot_names)

    return {
        "sig": ("CNA", cancer_type),
        "stat_df": None,
        KEY_MALREF: mal_ref,
        KEY_MALPROP: mal_prop,
    }


def _chunked_correlation(
    centered: np.ndarray,
    sig: np.ndarray,
    spot_names: np.ndarray,
    chunk_size: int = 5000,
) -> np.ndarray:
    """Compute Pearson correlation in chunks."""
    n_spots = centered.shape[1]
    n_chunks = int(np.ceil(n_spots / chunk_size))
    mal_prop = np.zeros(n_spots)

    for i in range(n_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, n_spots)
        cor_sig = cormat(centered[:, start:end], sig)
        mal_prop[start:end] = cor_sig["cor_r"].values

    return mal_prop


def _depth_only_failures(stat_df: pd.DataFrame) -> str:
    """Clusters with a significant positive signature correlation but
    below-average depth (the criterion a clear tumour cluster can still fail)."""
    signal = (
        (stat_df["mean"] > 0)
        & (stat_df["wilcoxTestG0"] < 0.05)
        & ~stat_df["clusterMal"]
        & (stat_df["seq_depth_diff"] <= 0)
    )
    return (
        f"{int(signal.sum())} cluster(s) correlated with it "
        "(Wilcoxon p < 0.05) but below the mean depth"
    )


def _compute_cluster_stats(
    cor_sig: pd.DataFrame,
    clustering: pd.Series,
    seq_depth: pd.Series,
) -> pd.DataFrame:
    """Compute per-cluster statistics for tumor detection."""
    clusters = sorted(clustering.unique())
    records = []

    global_fraction = (
        (cor_sig["cor_r"].values > 0) & (cor_sig["cor_padj"].values < 0.25)
    ).sum() / len(cor_sig)

    for c in clusters:
        mask = clustering == c
        cor_c = cor_sig.loc[mask]
        depth_c = seq_depth.loc[mask]

        n = mask.sum()
        mean_cor = cor_c["cor_r"].mean()

        # Wilcoxon test: is correlation > 0?
        try:
            _, wt_p = stats.wilcoxon(
                cor_c["cor_r"].values,
                alternative="greater",
            )
        except ValueError:
            wt_p = 1.0

        frac_padj = (
            (cor_c["cor_r"].values > 0) & (cor_c["cor_padj"].values < 0.25)
        ).sum() / n

        depth_diff = depth_c.mean() - seq_depth.mean()

        cluster_mal = (
            depth_diff > 0
            and mean_cor > 0
            and wt_p < 0.05
            and frac_padj >= global_fraction
        )

        records.append(
            {
                "cluster": c,
                "spotNum": n,
                "mean": mean_cor,
                "wilcoxTestG0": wt_p,
                "fraction_spot_padj": frac_padj,
                "seq_depth_diff": depth_diff,
                "clusterMal": cluster_mal,
            }
        )

    return pd.DataFrame(records).set_index("cluster")


# ---------------------------------------------------------------------------
# Stage 2: Hierarchical constrained deconvolution — helpers
# ---------------------------------------------------------------------------


def _intersect_and_normalize(
    ST: sparse.spmatrix | np.ndarray,
    gene_names: np.ndarray,
    reference: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, set[str]]:
    """Intersect genes, subset ST, and CPM-normalize both matrices.

    Returns
    -------
    ST_cpm : (n_genes, n_spots) float64 CPM-normalized expression matrix
    ref_cpm : (n_genes, n_ref_types) float64 CPM-normalized reference
    olp_genes : 1-D array of overlapping gene names
    olp_set : set of overlapping gene names (for fast membership tests)
    """
    ref_gene_set = set(reference.index)
    olp_mask = np.array([g in ref_gene_set for g in gene_names])
    olp_genes = gene_names[olp_mask]
    olp_set = set(olp_genes)
    gene_idx = np.where(olp_mask)[0]

    ST_sub = ST[gene_idx]

    # CPM normalize ST
    ST_cpm = to_dense_float64(ST_sub)
    col_sums = ST_cpm.sum(axis=0)
    ST_cpm = ST_cpm / col_sums[np.newaxis, :] * 1e6

    # CPM normalize reference
    ref_sub = reference.loc[olp_genes]
    ref_cpm = ref_sub.values.astype(np.float64)
    ref_col_sums = ref_cpm.sum(axis=0)
    ref_cpm = ref_cpm / ref_col_sums[np.newaxis, :] * 1e6

    return ST_cpm, ref_cpm, olp_genes, olp_set


def _remove_nan_spots(
    ST_cpm: np.ndarray,
    spot_names: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop spots whose first gene is NaN, return filtered matrix and names."""
    nan_mask = ~np.isnan(ST_cpm[0, :])
    return ST_cpm[:, nan_mask], np.asarray(spot_names)[nan_mask]


def _subtract_malignant_contribution(
    ST_cpm: np.ndarray,
    valid_spots: np.ndarray,
    mal_prop: pd.Series | pd.DataFrame,
    mal_ref: pd.Series | pd.DataFrame | None,
    olp_genes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the malignant signal from the mixture.

    Returns
    -------
    mixture_minus_mal : (n_genes, n_spots) residual expression
    mal_prop_arr : (n_spots,) malignant proportion per spot
    """
    if isinstance(mal_prop, pd.DataFrame):
        mal_prop_reindexed = mal_prop.reindex(columns=valid_spots, fill_value=0.0)
        mal_prop_arr = mal_prop_reindexed.sum(axis=0).values.astype(np.float64)
    else:
        mal_prop_arr = mal_prop.reindex(valid_spots, fill_value=0.0).values.astype(
            np.float64
        )

    if mal_prop_arr.sum() > 0 and mal_ref is not None:
        if isinstance(mal_ref, pd.DataFrame):
            shared_types = [t for t in mal_ref.columns if t in mal_prop_reindexed.index]
            mal_ref_aligned = mal_ref[shared_types]
            mal_prop_aligned = mal_prop_reindexed.loc[shared_types]
            mal_ref_sub = mal_ref_aligned.reindex(olp_genes).values.astype(np.float64)
            mal_ref_sub = np.nan_to_num(mal_ref_sub)
            col_sums = mal_ref_sub.sum(axis=0)
            col_sums[col_sums == 0] = 1
            mal_ref_cpm = mal_ref_sub * 1e6 / col_sums
            known_fracs = mal_prop_aligned.values  # (n_types, n_spots)
            mixture_mal = mal_ref_cpm @ known_fracs
            mixture_minus_mal = ST_cpm - mixture_mal
        else:
            mal_ref_sub = mal_ref.reindex(olp_genes).values.astype(np.float64)
            if np.isnan(mal_ref_sub).any():
                mal_ref_sub = np.nan_to_num(mal_ref_sub)
            mal_ref_cpm = (
                mal_ref_sub * 1e6 / mal_ref_sub.sum()
                if mal_ref_sub.sum() > 0
                else mal_ref_sub
            )
            mixture_mal = np.outer(mal_ref_cpm, mal_prop_arr)
            mixture_minus_mal = ST_cpm - mixture_mal
    else:
        mixture_minus_mal = ST_cpm

    return mixture_minus_mal, mal_prop_arr


def _collect_signature_genes(
    type_keys: list[str],
    signature: dict[str, list[str]],
    olp_set: set[str],
) -> list[str]:
    """Gather unique signature genes for *type_keys*, preserving first-occurrence order."""
    seen: set[str] = set()
    sig_genes: list[str] = []
    for k in type_keys:
        if k in signature:
            for g in signature[k]:
                if g not in seen:
                    seen.add(g)
                    if g in olp_set:
                        sig_genes.append(g)
    return sig_genes


def _gene_indices(sig_genes: list[str], olp_genes: np.ndarray) -> np.ndarray:
    """Return integer indices into *olp_genes* for each gene in *sig_genes*."""
    # Build dict keeping first occurrence to match prior np.where behaviour
    gene_to_idx: dict[str, int] = {}
    for i, g in enumerate(olp_genes):
        if g not in gene_to_idx:
            gene_to_idx[g] = i
    return np.array([gene_to_idx[g] for g in sig_genes])


def _ref_col_indices(types: list[str], ref_columns: pd.Index | list[str]) -> list[int]:
    """Return column indices in *ref_columns* for each type in *types*."""
    if isinstance(ref_columns, pd.Index):
        return list(ref_columns.get_indexer(types))
    col_map = {t: i for i, t in enumerate(ref_columns)}
    return [col_map[t] for t in types]


def _normalize_level1(
    prop_mat_l1: pd.DataFrame,
    mode: str,
    unidentifiable: bool,
    valid_spots: np.ndarray,
) -> pd.DataFrame:
    """Apply mode-specific normalization after Level 1 deconvolution."""
    if unidentifiable:
        if mode == "standard":
            unid = 1 - prop_mat_l1.sum(axis=0)
            unid_row = pd.DataFrame(
                [unid.values], index=[LABEL_UNIDENTIFIABLE], columns=valid_spots
            )
            prop_mat_l1 = pd.concat([prop_mat_l1, unid_row])
        elif mode == "deconvWithSC_alt":
            non_mal = prop_mat_l1.iloc[1:]
            non_mal_sums = non_mal.sum(axis=0)
            non_mal_norm = non_mal / non_mal_sums * (1 - prop_mat_l1.iloc[0])
            # Fully malignant spots have all-zero non-malignant rows (0/0);
            # their non-malignant fractions are 0, not NaN.
            prop_mat_l1.iloc[1:] = non_mal_norm.fillna(0.0)
        elif mode == "deconvWithSC":
            col_sums = prop_mat_l1.sum(axis=0)
            prop_mat_l1 = prop_mat_l1 / col_sums
    return prop_mat_l1


def _run_level1_deconvolution(
    mixture_minus_mal: np.ndarray,
    ref_cpm: np.ndarray,
    reference: pd.DataFrame,
    signature: dict[str, list[str]],
    olp_genes: np.ndarray,
    olp_set: set[str],
    level1_types: list[str],
    mal_prop_arr: np.ndarray,
    valid_spots: np.ndarray,
    mode: str,
    unidentifiable: bool,
    n_jobs: int,
    solver: str,
) -> pd.DataFrame:
    """Estimate major-lineage proportions (Level 1 of the hierarchy)."""
    logger.info("Stage 2 - Level 1. Estimate the major lineage.")

    sig_keys = list(level1_types) + (["T cell"] if "T cell" in signature else [])
    sig_genes_l1 = _collect_signature_genes(sig_keys, signature, olp_set)
    sig_idx = _gene_indices(sig_genes_l1, olp_genes)

    mixture_l1 = mixture_minus_mal[sig_idx]
    ref_l1 = ref_cpm[sig_idx][:, _ref_col_indices(level1_types, reference.columns)]

    n_cell = ref_l1.shape[1]
    n_spot = mixture_l1.shape[1]
    theta_sum = (1 - mal_prop_arr) - THETA_SUM_SLACK

    prop_l1 = _solve_constrained_batch(
        ref_l1,
        mixture_l1,
        n_cell,
        theta_sum,
        pp_min_arr=(
            np.zeros(n_spot) if unidentifiable else (1 - mal_prop_arr - PP_MIN_SLACK)
        ),
        pp_max_arr=1 - mal_prop_arr,
        n_jobs=n_jobs,
        solver=solver,
    )

    prop_mat_l1 = pd.DataFrame(prop_l1, index=level1_types, columns=valid_spots)

    if mode in ("standard", "deconvWithSC_alt"):
        mal_row = pd.DataFrame(
            [mal_prop_arr], index=[LABEL_MALIGNANT], columns=valid_spots
        )
        prop_mat_l1 = pd.concat([mal_row, prop_mat_l1])

    return _normalize_level1(prop_mat_l1, mode, unidentifiable, valid_spots)


def _run_level2_sublineages(
    prop_mat_l1: pd.DataFrame,
    mixture_minus_mal: np.ndarray,
    ref_cpm: np.ndarray,
    reference: pd.DataFrame,
    signature: dict[str, list[str]],
    olp_genes: np.ndarray,
    olp_set: set[str],
    tree: dict[str, list[str]],
    level1_types: list[str],
    valid_spots: np.ndarray,
    mode: str,
    macrophage_other: bool,
    n_jobs: int,
    solver: str,
) -> pd.DataFrame:
    """Estimate sub-lineage proportions (Level 2) for each major lineage."""
    if mode != "deconvMal":
        logger.info("Stage 2 - Level 2. Estimate the sub lineage.")

    for cell_spe, subtypes in tree.items():
        if len(subtypes) < 2 or cell_spe not in prop_mat_l1.index:
            continue

        logger.info(f"                  > {cell_spe}:")

        subtypes_no_other = [s for s in subtypes if s != LABEL_MACROPHAGE_OTHER]
        subtypes_in_ref = [s for s in subtypes_no_other if s in reference.columns]
        if len(subtypes_in_ref) == 0:
            continue

        # Subtract other lineages' contribution
        other_types_in_l1 = [
            t for t in level1_types if t != cell_spe and t in prop_mat_l1.index
        ]
        if other_types_in_l1:
            other_ref_idx = _ref_col_indices(other_types_in_l1, reference.columns)
            other_contribution = (
                ref_cpm[:, other_ref_idx] @ prop_mat_l1.loc[other_types_in_l1].values
            )
            mixture_l2 = mixture_minus_mal - other_contribution
        else:
            mixture_l2 = mixture_minus_mal.copy()

        # Signature genes for this lineage
        sig_genes_l2 = _collect_signature_genes(subtypes_in_ref, signature, olp_set)
        if len(sig_genes_l2) == 0:
            continue

        sig_idx_l2 = _gene_indices(sig_genes_l2, olp_genes)
        ref_idx_l2 = _ref_col_indices(subtypes_in_ref, reference.columns)

        mix_l2 = mixture_l2[sig_idx_l2]
        ref_l2 = ref_cpm[sig_idx_l2][:, ref_idx_l2]

        n_cell_l2 = ref_l2.shape[1]
        theta_sum_l2 = prop_mat_l1.loc[cell_spe].values - THETA_SUM_SLACK

        if cell_spe == "Macrophage" and macrophage_other:
            pp_min_l2 = np.zeros(len(valid_spots))
        else:
            pp_min_l2 = prop_mat_l1.loc[cell_spe].values - PP_MIN_SLACK

        pp_max_l2 = prop_mat_l1.loc[cell_spe].values

        prop_l2 = _solve_constrained_batch(
            ref_l2,
            mix_l2,
            n_cell_l2,
            theta_sum_l2,
            pp_min_arr=pp_min_l2,
            pp_max_arr=pp_max_l2,
            n_jobs=n_jobs,
            solver=solver,
        )

        sub_df = pd.DataFrame(prop_l2, index=subtypes_in_ref, columns=valid_spots)

        if mode == "standard" and macrophage_other and cell_spe == "Macrophage":
            mac_other = prop_mat_l1.loc[cell_spe] - sub_df.sum(axis=0)
            mac_other_row = pd.DataFrame(
                [mac_other.values],
                index=[LABEL_MACROPHAGE_OTHER],
                columns=valid_spots,
            )
            sub_df = pd.concat([sub_df, mac_other_row])

        prop_mat_l1 = pd.concat([prop_mat_l1, sub_df])

    return prop_mat_l1


# ---------------------------------------------------------------------------
# Stage 2: Hierarchical constrained deconvolution — entry points
# ---------------------------------------------------------------------------


def _spatial_deconv(
    ST: sparse.spmatrix | np.ndarray,
    gene_names: np.ndarray,
    spot_names: np.ndarray,
    ref: dict[str, Any],
    mal_prop: pd.Series | pd.DataFrame,
    mal_ref: pd.Series | pd.DataFrame | None,
    mode: str = "standard",
    unidentifiable: bool = True,
    macrophage_other: bool = True,
    n_jobs: int = 1,
    solver: str = "auto",
) -> pd.DataFrame:
    """Dispatch spatial deconvolution to the appropriate backend.

    Currently delegates to _spatial_deconv_python; serves as the
    future extension point for GPU-accelerated deconvolution.

    Returns
    -------
    pd.DataFrame : cell_types x spots proportion matrix
    """
    return _spatial_deconv_python(
        ST,
        gene_names,
        spot_names,
        ref,
        mal_prop,
        mal_ref,
        mode,
        unidentifiable,
        macrophage_other,
        n_jobs,
        solver=solver,
    )


def _spatial_deconv_python(
    ST: sparse.spmatrix | np.ndarray,
    gene_names: np.ndarray,
    spot_names: np.ndarray,
    ref: dict[str, Any],
    mal_prop: pd.Series,
    mal_ref: pd.Series | None,
    mode: str = "standard",
    unidentifiable: bool = True,
    macrophage_other: bool = True,
    n_jobs: int = 1,
    solver: str = "auto",
) -> pd.DataFrame:
    """Python fallback for hierarchical constrained deconvolution."""
    reference = ref["refProfiles"].copy()
    signature = ref["sigGenes"].copy()
    tree = ref["lineageTree"].copy()
    gene_weights = ref.get("gene_weights")  # None unless cross-subject weighting

    # Intersect genes, subset, and CPM-normalize
    ST_cpm, ref_cpm, olp_genes, olp_set = _intersect_and_normalize(
        ST,
        gene_names,
        reference.copy(),
    )
    reference = reference.loc[olp_genes]

    # Apply cross-subject gene weights (MuSiC-style)
    if gene_weights is not None:
        w = gene_weights.reindex(olp_genes, fill_value=1.0).values.astype(np.float64)
        w_sqrt = np.sqrt(w)  # sqrt so that ||W^{1/2}(Ax - b)||^2 = (Ax-b)^T W (Ax-b)
        ref_cpm = ref_cpm * w_sqrt[:, np.newaxis]
        ST_cpm = ST_cpm * w_sqrt[:, np.newaxis]
        logger.info(
            "Applied cross-subject gene weights: %d/%d genes weighted.",
            (w < 0.99).sum(),
            len(w),
        )

    # Drop NaN spots
    ST_cpm, valid_spots = _remove_nan_spots(ST_cpm, spot_names)

    # Subtract malignant contribution from mixture
    mixture_minus_mal, mal_prop_arr = _subtract_malignant_contribution(
        ST_cpm,
        valid_spots,
        mal_prop,
        mal_ref,
        olp_genes,
    )

    # Level 1: Major lineages
    level1_types = [t for t in tree.keys() if t in reference.columns]

    if mode != "deconvMal":
        prop_mat_l1 = _run_level1_deconvolution(
            mixture_minus_mal,
            ref_cpm,
            reference,
            signature,
            olp_genes,
            olp_set,
            level1_types,
            mal_prop_arr,
            valid_spots,
            mode,
            unidentifiable,
            n_jobs,
            solver,
        )
    else:
        prop_mat_l1 = pd.DataFrame(
            (
                1 - mal_prop_arr.reshape(1, -1)
                if isinstance(mal_prop_arr, np.ndarray)
                else [[1 - x for x in mal_prop_arr]]
            ),
            index=level1_types[:1],
            columns=valid_spots,
        )

    # Level 2: Sublineages
    prop_mat_l1 = _run_level2_sublineages(
        prop_mat_l1,
        mixture_minus_mal,
        ref_cpm,
        reference,
        signature,
        olp_genes,
        olp_set,
        tree,
        level1_types,
        valid_spots,
        mode,
        macrophage_other,
        n_jobs,
        solver,
    )

    # Post-processing: clip [0, 1]
    return prop_mat_l1.clip(0, 1)


def _solve_constrained_batch(
    A: np.ndarray,
    B: np.ndarray,
    n_cell: int,
    theta_sum: np.ndarray,
    pp_min_arr: np.ndarray,
    pp_max_arr: np.ndarray,
    n_jobs: int = 1,
    solver: str = "auto",
) -> np.ndarray:
    """Solve constrained least squares for all spots.

    Two-pass optimization matching R's SpaCET:
    1. Unweighted least squares
    2. Weighted by 1/(fitted + 1)

    Parameters
    ----------
    solver : str
        "auto" (default): NNLS for ppmin=0; for ppmin>0 the QP is solved
        exactly (batched interior point, identical on CPU and GPU).
        "r_compat": R's constrOptim for all levels (reproduces R, slower; its
        Nelder-Mead search can stop short of the optimum). Always CPU.
        "fast": Always use NNLS/trust-constr (fastest, lower R concordance).
    """
    has_lower_bound = np.any(pp_min_arr > 1e-10)

    if solver == "r_compat":
        return _solve_constr_optim(
            A, B, n_cell, theta_sum, pp_min_arr, pp_max_arr, n_jobs
        )
    elif solver == "fast":
        if has_lower_bound:
            return _solve_trust_constr(
                A, B, n_cell, theta_sum, pp_min_arr, pp_max_arr, n_jobs
            )
        return _solve_nnls(A, B, n_cell, theta_sum, pp_max_arr, n_jobs)
    else:  # auto
        if has_lower_bound:
            return _solve_qp_exact(A, B, n_cell, theta_sum, pp_min_arr, pp_max_arr)
        return _solve_nnls(A, B, n_cell, theta_sum, pp_max_arr, n_jobs)


def _solve_qp_exact(
    A: np.ndarray,
    B: np.ndarray,
    n_cell: int,
    theta_sum: np.ndarray,
    pp_min_arr: np.ndarray,
    pp_max_arr: np.ndarray,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Two-pass constrained least squares (as in R) with exact QP solves.

    Pass 1 minimises ||A x - b||^2, pass 2 the same weighted by
    1/(A x1 + 1), each subject to x >= 0 and ppmin <= sum(x) <= ppmax.
    All spots are solved together by ``_qp_box_sum_ipm`` on the GPU when
    active, else with NumPy (same algorithm).
    """
    from spatialgpu.core.backend import get_backend

    if get_backend().is_gpu_active:
        import cupy as xp
    else:
        xp = np

    n_spots = B.shape[1]
    X = np.empty((n_cell, n_spots))
    degenerate = theta_sum <= DEGENERATE_THETA_SUM
    X[:, degenerate] = np.maximum(theta_sum[degenerate], 0) / n_cell
    todo = np.flatnonzero(~degenerate)

    A_x = xp.asarray(A, dtype=xp.float64)
    AtA = A_x.T @ A_x
    for start in range(0, len(todo), chunk_size):
        idx = todo[start : start + chunk_size]
        B_x = xp.asarray(B[:, idx], dtype=xp.float64)
        lo = xp.asarray(pp_min_arr[idx], dtype=xp.float64)
        hi = xp.asarray(pp_max_arr[idx], dtype=xp.float64)
        n = len(idx)

        Q = xp.broadcast_to(AtA, (n, n_cell, n_cell))
        x1 = _qp_box_sum_ipm(Q, -(A_x.T @ B_x).T, lo, hi, xp)

        w = 1.0 / (A_x @ x1.T + 1.0)  # (genes, n)
        Aw = A_x.T[None, :, :] * w.T[:, None, :]  # (n, k, genes)
        Qw = Aw @ A_x
        cw = -xp.einsum("nkg,gn->nk", Aw, B_x)
        x2 = _qp_box_sum_ipm(Qw, cw, lo, hi, xp)

        X[:, idx] = (xp.asnumpy(x2) if xp is not np else x2).T
    return X


def _degenerate_props(theta_sum: float, n_cell: int) -> np.ndarray:
    """Even split of a (near-)zero theta_sum, used instead of solving."""
    return np.full(n_cell, max(theta_sum, 0) / n_cell)


def _qp_box_sum_ipm(Q, c, lo, hi, xp=np, n_iter=80, tol=1e-12):
    """Solve min 0.5 x'Qx + c'x  s.t.  x >= 0, lo <= sum(x) <= hi, batched.

    Mehrotra predictor-corrector interior-point method on all problems at
    once (Q: (n, k, k), c: (n, k), lo/hi: (n,)) with a fixed iteration count
    and no host synchronisation, so the same code runs on NumPy and CuPy.
    The constraints are G x <= h with G = [-I; 1'; -1'], h = [0; hi; -lo].
    """
    n, k = c.shape
    # Per-problem scaling: the solution is unchanged, conditioning improves
    scale = xp.trace(Q, axis1=1, axis2=2) / k
    scale = xp.where(scale > 0, scale, 1.0)
    Q = Q / scale[:, None, None]
    c = c / scale[:, None]
    h = xp.concatenate([xp.zeros((n, k)), hi[:, None], -lo[:, None]], axis=1)

    def G(v):  # (n, k) -> (n, k+2)
        sv = v.sum(axis=1, keepdims=True)
        return xp.concatenate([-v, sv, -sv], axis=1)

    def Gt(u):  # (n, k+2) -> (n, k)
        return -u[:, :k] + (u[:, k] - u[:, k + 1])[:, None]

    eye = xp.eye(k)
    ones = xp.ones((k, k))

    x = ((lo + hi) / (2 * k))[:, None] * xp.ones((n, k))
    s = h - G(x)
    s = xp.maximum(s, 1e-8)
    z = xp.ones_like(s)
    m = k + 2

    def step_len(v, dv):
        ratio = xp.where(dv < 0, -v / xp.where(dv < 0, dv, -1.0), xp.inf)
        return xp.minimum(1.0, ratio.min(axis=1))

    for _ in range(n_iter):
        rd = xp.einsum("nij,nj->ni", Q, x) + c + Gt(z)
        rp = G(x) + s - h
        mu = (s * z).sum(axis=1) / m
        done = (mu < tol) & (xp.abs(rp).max(axis=1) < 1e-10)

        w = z / s
        M = Q + w[:, :k, None] * eye + (w[:, k] + w[:, k + 1])[:, None, None] * ones

        def newton(rc, rd=rd, rp=rp, w=w, M=M, s=s, z=z):
            rhs = -rd - Gt(w * rp - rc / s)
            dx = xp.linalg.solve(M, rhs[:, :, None])[:, :, 0]
            dz = w * (G(dx) + rp) - rc / s
            ds = (-rc - s * dz) / z
            return dx, ds, dz

        dx, ds, dz = newton(s * z)
        a = xp.minimum(step_len(s, ds), step_len(z, dz))
        mu_aff = ((s + a[:, None] * ds) * (z + a[:, None] * dz)).sum(axis=1) / m
        sigma = (mu_aff / xp.where(mu > 0, mu, 1.0)) ** 3
        dx, ds, dz = newton(s * z + ds * dz - (sigma * mu)[:, None])
        a = 0.99 * xp.minimum(step_len(s, ds), step_len(z, dz))
        a = xp.where(done, 0.0, a)[:, None]
        x = x + a * dx
        s = s + a * ds
        z = z + a * dz

    # Same criterion as `done` above; one host sync after the loop
    mu = (s * z).sum(axis=1) / m
    done = (mu < tol) & (xp.abs(G(x) + s - h).max(axis=1) < 1e-10)
    n_open = int((~done).sum())
    if n_open:
        warnings.warn(
            f"_qp_box_sum_ipm: {n_open} of {n} problems did not converge in "
            f"{n_iter} iterations",
            RuntimeWarning,
            stacklevel=2,
        )
    return xp.maximum(x, 0.0)


def _map_spots(
    solve_single, n_spots: int, n_jobs: int, prefer: str = "processes"
) -> list:
    """Apply ``solve_single`` to every spot, optionally in parallel.

    Spots are split into ``n_jobs`` contiguous blocks, one task per worker:
    ``solve_single`` closes over the full mixture matrix, which joblib would
    otherwise pickle for every task batch (n_jobs=4 was slower than 1).
    ``prefer="threads"`` suits solvers that release the GIL (scipy nnls) and
    avoids process start-up; pure-Python solvers need processes.
    Results keep spot order.
    """
    if n_jobs == 1:
        return [solve_single(i) for i in range(n_spots)]

    from joblib import Parallel, delayed

    blocks = [b for b in np.array_split(np.arange(n_spots), n_jobs) if len(b)]
    per_block = Parallel(n_jobs=n_jobs, prefer=prefer)(
        delayed(_solve_block)(solve_single, b) for b in blocks
    )
    return [r for block in per_block for r in block]


def _solve_block(solve_single, idx) -> list:
    return [solve_single(int(i)) for i in idx]


def _solve_nnls(
    A: np.ndarray,
    B: np.ndarray,
    n_cell: int,
    theta_sum: np.ndarray,
    pp_max_arr: np.ndarray,
    n_jobs: int = 1,
) -> np.ndarray:
    """Fast NNLS solver for Level 1 (ppmin=0)."""
    from spatialgpu.core.backend import get_backend

    backend = get_backend()
    if backend.is_gpu_active:
        return _solve_nnls_gpu(A, B, n_cell, theta_sum, pp_max_arr)

    from scipy.optimize import nnls

    n_spots = B.shape[1]

    def solve_single(i: int) -> np.ndarray:
        ts = theta_sum[i]
        if ts <= DEGENERATE_THETA_SUM:
            return _degenerate_props(ts, n_cell)

        b = B[:, i]
        ppmax = float(pp_max_arr[i])

        prop, _ = nnls(A, b)
        s = np.sum(prop)
        if s > ppmax and s > 0:
            prop = prop * (ppmax / s)

        bhat = A @ prop
        w = 1.0 / np.sqrt(bhat + 1.0)
        Aw = A * w[:, np.newaxis]
        bw = b * w
        prop2, _ = nnls(Aw, bw)
        s2 = np.sum(prop2)
        if s2 > ppmax and s2 > 0:
            prop2 = prop2 * (ppmax / s2)

        return prop2

    # scipy nnls releases the GIL: threads parallelise it without start-up cost
    results = _map_spots(solve_single, n_spots, n_jobs, prefer="threads")

    return np.column_stack(results)


def _solve_nnls_gpu(
    A: np.ndarray,
    B: np.ndarray,
    n_cell: int,
    theta_sum: np.ndarray,
    pp_max_arr: np.ndarray,
) -> np.ndarray:
    """GPU NNLS for Level 1 (ppmin=0): ``_solve_nnls_batched`` on CuPy."""
    import cupy as cp

    return _solve_nnls_batched(A, B, n_cell, theta_sum, pp_max_arr, xp=cp)


def _solve_nnls_batched(
    A: np.ndarray,
    B: np.ndarray,
    n_cell: int,
    theta_sum: np.ndarray,
    pp_max_arr: np.ndarray,
    xp=np,
    chunk_size: int = 4096,
) -> np.ndarray:
    """The two passes of ``_solve_nnls`` for all spots at once (NumPy or CuPy).

    Pass 1 needs one Gram matrix A'A for every spot; pass 2's weights 1/(A x1 + 1)
    give per-spot Grams, formed for a chunk of spots by one matrix product.
    Each pass is solved by ``_nnls_batched``, which returns the exact NNLS
    solution (the one scipy's ``nnls`` finds), so this matches the CPU path.
    """
    n_spots = B.shape[1]
    X = np.empty((n_cell, n_spots))
    degenerate = theta_sum <= DEGENERATE_THETA_SUM
    X[:, degenerate] = np.maximum(theta_sum[degenerate], 0) / n_cell
    todo = np.flatnonzero(~degenerate)

    A_x = xp.asarray(A, dtype=xp.float64)
    AtA = A_x.T @ A_x
    AA = (A_x[:, :, None] * A_x[:, None, :]).reshape(A_x.shape[0], n_cell * n_cell)

    def cap(x, ppmax):  # rescale to ppmax where the sum exceeds it, as _solve_nnls
        s = x.sum(axis=1)
        over = (s > ppmax) & (s > 0)
        return xp.where(over[:, None], x * (ppmax / xp.where(over, s, 1.0))[:, None], x)

    for start in range(0, len(todo), chunk_size):
        idx = todo[start : start + chunk_size]
        B_x = xp.asarray(B[:, idx], dtype=xp.float64)
        ppmax = xp.asarray(pp_max_arr[idx], dtype=xp.float64)

        x1 = cap(_nnls_batched(AtA, (A_x.T @ B_x).T, xp), ppmax)
        w = 1.0 / (A_x @ x1.T + 1.0)  # (genes, n)
        Qw = (AA.T @ w).T.reshape(-1, n_cell, n_cell)
        x2 = cap(_nnls_batched(Qw, (A_x.T @ (w * B_x)).T, xp, x0=x1), ppmax)

        X[:, idx] = (xp.asnumpy(x2) if xp is not np else x2).T
    return X


def _nnls_batched(Q, c, xp=np, x0=None, max_iter=20000, check_every=25, tol=1e-10):
    """Solve min x'Qx - 2c'x  s.t.  x >= 0 for every row of c, batched.

    Q: (k, k) shared or (n, k, k) per problem; c: (n, k). Accelerated projected
    gradient (FISTA with adaptive restart) on all problems at once; every
    ``check_every`` iterations each open problem's current support is solved
    exactly, and the problem is closed when that solution satisfies the KKT
    conditions (>= 0 on the support, gradient >= 0 off it) -- the optimality
    test of Lawson-Hanson, so a closed problem has the exact NNLS solution.
    """
    n, k = c.shape
    shared = Q.ndim == 2
    L = 2.0 * (xp.full(n, float(xp.linalg.eigvalsh(Q)[-1])) if shared else xp.linalg.eigvalsh(Q)[:, -1])
    L = xp.where(L > 0, L, 1.0)

    def grad(x, q=Q, cc=c):
        return 2.0 * ((x @ q) if q.ndim == 2 else (q * x[:, None, :]).sum(axis=2)) - 2.0 * cc

    eye = xp.eye(k)
    x = xp.zeros((n, k)) if x0 is None else xp.maximum(x0, 0.0)
    y = x.copy()
    t = xp.ones(n)
    done = xp.zeros(n, dtype=bool)
    scale = xp.abs(c).max(axis=1) + 1.0
    for it in range(1, max_iter + 1):
        xn = xp.maximum(y - grad(y) / L[:, None], 0.0)
        tn = (1 + xp.sqrt(1 + 4 * t * t)) / 2
        restart = ((y - xn) * (xn - x)).sum(axis=1) > 0
        y = xn + xp.where(restart, 0.0, (t - 1) / tn)[:, None] * (xn - x)
        t = xp.where(restart, 1.0, tn)
        x = xp.where(done[:, None], x, xn)
        if it % check_every:
            continue
        op = xp.flatnonzero(~done)
        if op.size == 0:
            break
        S = x[op] > 0
        Qo = Q if shared else Q[op]
        Qb = xp.broadcast_to(Qo, (op.size, k, k))
        M = xp.where(S[:, :, None] & S[:, None, :], Qb, 0.0) + xp.where(S[:, :, None], 0.0, eye)
        xs = xp.linalg.solve(M, xp.where(S, c[op], 0.0)[:, :, None])[:, :, 0]
        xs = xp.where(S, xs, 0.0)
        g = grad(xs, Qo, c[op])
        ok = (xs >= 0).all(axis=1) & ((g >= -1e-9 * scale[op, None]) | S).all(axis=1)
        f = op[ok]
        x[f] = xs[ok]
        y[f] = xs[ok]
        done[f] = True
    else:
        # Not closed by the exact support solve: accept the iterate if it is stationary
        op = xp.flatnonzero(~done)
        r = xp.abs(x[op] - xp.maximum(x[op] - grad(x[op], Q if shared else Q[op], c[op]) / L[op, None], 0.0)).max(axis=1)
        n_open = int((r * L[op] > tol * scale[op]).sum())
        if n_open:
            warnings.warn(
                f"_nnls_batched: {n_open} of {n} problems did not converge in {max_iter} iterations",
                RuntimeWarning,
                stacklevel=2,
            )
    return x


def _solve_constr_optim(
    A: np.ndarray,
    B: np.ndarray,
    n_cell: int,
    theta_sum: np.ndarray,
    pp_min_arr: np.ndarray,
    pp_max_arr: np.ndarray,
    n_jobs: int = 1,
) -> np.ndarray:
    """R-compatible solver using constrOptim (Nelder-Mead + log-barrier).

    Matches R's stats::constrOptim(grad=NULL) for Level 2 deconvolution.
    Two-pass: unweighted LS, then weighted by 1/(fitted + 1). Runs on CPU.
    """

    from spatialgpu.deconvolution.constr_optim import constr_optim

    n_spots = B.shape[1]

    # Constraint matrix: x_i >= 0, sum(x) >= ppmin, sum(x) <= ppmax
    ui = np.vstack([np.eye(n_cell), np.ones((1, n_cell)), -np.ones((1, n_cell))])

    def solve_single(i: int) -> np.ndarray:
        ts = theta_sum[i]
        if ts <= DEGENERATE_THETA_SUM:
            return _degenerate_props(ts, n_cell)

        b = B[:, i]
        ppmin = float(pp_min_arr[i])
        ppmax = float(pp_max_arr[i])

        # Initial point: thetaSum/nCell (matches R exactly)
        theta0 = np.full(n_cell, ts / n_cell)
        ci = np.concatenate([np.zeros(n_cell), [ppmin], [-ppmax]])

        # Pass 1: unweighted least squares
        def f0(x, A_mat, b_vec):
            return float(np.sum((A_mat @ x - b_vec) ** 2))

        try:
            prop, _ = constr_optim(theta0, f0, ui, ci, args=(A, b))
        except (ValueError, RuntimeError):
            prop = theta0.copy()

        # Pass 2: weighted by 1/(fitted + 1), same initial theta (matches R)
        bhat = A @ prop

        def fw(x, A_mat, b_vec):
            return float(np.sum((A_mat @ x - b_vec) ** 2 / (bhat + 1.0)))

        try:
            prop2, _ = constr_optim(theta0, fw, ui, ci, args=(A, b))
        except (ValueError, RuntimeError):
            prop2 = prop

        return np.clip(prop2, 0.0, None)

    results = _map_spots(solve_single, n_spots, n_jobs)

    return np.column_stack(results)


def _solve_trust_constr(
    A: np.ndarray,
    B: np.ndarray,
    n_cell: int,
    theta_sum: np.ndarray,
    pp_min_arr: np.ndarray,
    pp_max_arr: np.ndarray,
    n_jobs: int = 1,
) -> np.ndarray:
    """Trust-constr solver for Level 2 (ppmin>0, needs both bounds)."""
    from spatialgpu.core.backend import get_backend

    backend = get_backend()
    if backend.is_gpu_active:
        return _solve_trust_constr_gpu(A, B, n_cell, theta_sum, pp_min_arr, pp_max_arr)

    import warnings

    from scipy.optimize import Bounds, LinearConstraint, minimize

    n_spots = B.shape[1]

    AtA = A.T @ A
    At = A.T
    two_AtA = 2.0 * AtA
    bnds = Bounds(lb=np.zeros(n_cell), ub=np.full(n_cell, np.inf))
    sum_row = np.ones((1, n_cell))

    def solve_single(i: int) -> np.ndarray:
        ts = theta_sum[i]
        if ts <= DEGENERATE_THETA_SUM:
            return _degenerate_props(ts, n_cell)

        b = B[:, i]
        ppmin = float(pp_min_arr[i])
        ppmax = float(pp_max_arr[i])

        theta0 = np.full(n_cell, 0.5 * ts / n_cell)
        lc = LinearConstraint(sum_row, lb=ppmin, ub=ppmax)

        Atb = At @ b

        def f0(th):
            return float(th @ AtA @ th - 2.0 * Atb @ th)

        def g0(th):
            return 2.0 * (AtA @ th - Atb)

        def h0(th):
            return two_AtA

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res1 = minimize(
                f0,
                theta0,
                jac=g0,
                hess=h0,
                method="trust-constr",
                bounds=bnds,
                constraints=lc,
                options={"maxiter": 500, "gtol": 1e-15},
            )
        prop = np.clip(res1.x, 0.0, None)

        bhat = A @ prop
        w = 1.0 / (bhat + 1.0)
        Aw = A * np.sqrt(w[:, np.newaxis])
        bw = b * np.sqrt(w)
        AtwAw = Aw.T @ Aw
        Atwbw = Aw.T @ bw
        two_AtwAw = 2.0 * AtwAw

        def fw(th):
            return float(th @ AtwAw @ th - 2.0 * Atwbw @ th)

        def gw(th):
            return 2.0 * (AtwAw @ th - Atwbw)

        def hw(th):
            return two_AtwAw

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res2 = minimize(
                fw,
                theta0,
                jac=gw,
                hess=hw,
                method="trust-constr",
                bounds=bnds,
                constraints=lc,
                options={"maxiter": 500, "gtol": 1e-15},
            )
        return np.clip(res2.x, 0.0, None)

    results = _map_spots(solve_single, n_spots, n_jobs)

    return np.column_stack(results)


def _solve_trust_constr_gpu(
    A: np.ndarray,
    B: np.ndarray,
    n_cell: int,
    theta_sum: np.ndarray,
    pp_min_arr: np.ndarray,
    pp_max_arr: np.ndarray,
) -> np.ndarray:
    """GPU-accelerated trust-constr solver for Level 2 (ppmin>0)."""
    import cupy as cp

    from spatialgpu.core.gpu_ops import gpu_solve_qp

    n_spots = B.shape[1]
    A_gpu = cp.asarray(A, dtype=np.float64)
    B_gpu = cp.asarray(B, dtype=np.float64)
    AtA_gpu = A_gpu.T @ A_gpu

    results = []
    for i in range(n_spots):
        ts = theta_sum[i]
        if ts <= DEGENERATE_THETA_SUM:
            results.append(_degenerate_props(ts, n_cell))
            continue

        b_gpu = B_gpu[:, i]
        ppmin = float(pp_min_arr[i])
        ppmax = float(pp_max_arr[i])

        # Pass 1
        Atb_gpu = A_gpu.T @ b_gpu
        prop_gpu = gpu_solve_qp(AtA_gpu, Atb_gpu, n_cell, ppmin, ppmax)

        # Pass 2: weighted
        bhat_gpu = A_gpu @ prop_gpu
        w_gpu = 1.0 / (bhat_gpu + 1.0)
        sqrt_w = cp.sqrt(w_gpu)
        Aw_gpu = A_gpu * sqrt_w[:, cp.newaxis]
        bw_gpu = b_gpu * sqrt_w
        AtA_w_gpu = Aw_gpu.T @ Aw_gpu
        Atb_w_gpu = Aw_gpu.T @ bw_gpu
        prop2_gpu = gpu_solve_qp(AtA_w_gpu, Atb_w_gpu, n_cell, ppmin, ppmax)

        results.append(cp.asnumpy(cp.maximum(prop2_gpu, 0.0)))

    return np.column_stack(results)


def _compute_mal_ref(
    counts: sparse.spmatrix | np.ndarray,
    gene_names: np.ndarray,
    spot_mal_idx: np.ndarray,
) -> pd.Series:
    """Compute malignant reference (mean CPM of malignant spots)."""
    mal_counts = counts[:, spot_mal_idx]
    mal_dense = to_dense_float64(mal_counts)
    mal_col_sums = mal_dense.sum(axis=0)
    mal_cpm = mal_dense / mal_col_sums[np.newaxis, :] * 1e6
    mal_ref = np.nanmean(mal_cpm, axis=1)
    return pd.Series(mal_ref, index=gene_names)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _get_counts_genes_by_spots(adata: ad.AnnData) -> sparse.spmatrix | np.ndarray:
    """Get count matrix in genes x spots orientation."""
    X = adata.X
    if sparse.issparse(X):
        return X.T.tocsc()
    return X.T.copy()


def _merge_references(ref: dict, ref_normal: dict) -> dict:
    """Merge normal tissue reference into main reference."""
    ref_profiles = ref["refProfiles"]
    ref_normal_profiles = ref_normal["refProfiles"]

    olp = ref_profiles.index.intersection(ref_normal_profiles.index)
    merged_profiles = pd.concat(
        [ref_profiles.loc[olp], ref_normal_profiles.loc[olp]], axis=1
    )

    merged_sig = {**ref["sigGenes"], **ref_normal["sigGenes"]}
    merged_tree = {**ref["lineageTree"], **ref_normal["lineageTree"]}

    return {
        "refProfiles": merged_profiles,
        "sigGenes": merged_sig,
        "lineageTree": merged_tree,
    }
