"""Gene set scoring for spatial transcriptomics.

UCell-equivalent rank-based gene set scoring.
Equivalent to SpaCET.GeneSetScore() in R.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from spatialgpu.core.array_utils import ensure_dense
from spatialgpu.deconvolution._keys import KEY_GENESET, UNS_SPACET
from spatialgpu.deconvolution.reference import load_gene_set

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)


def gene_set_score(
    adata: ad.AnnData,
    gene_sets: str | dict[str, list[str]],
) -> ad.AnnData:
    """Calculate gene set scores per spot using UCell-like ranking.

    Equivalent to SpaCET.GeneSetScore() in R.

    Parameters
    ----------
    adata : AnnData
        Spatial transcriptomics data with raw counts in X.
    gene_sets : str or dict
        Either a string for built-in sets ('Hallmark', 'CancerCellState', 'TLS')
        or a dict mapping set names to gene lists.

    Returns
    -------
    AnnData with scores in adata.uns['spacet']['GeneSetScore']
    """
    if isinstance(gene_sets, str):
        if gene_sets not in ("Hallmark", "CancerCellState", "TLS"):
            raise ValueError(
                "gene_sets must be a dict or one of 'Hallmark', 'CancerCellState', 'TLS'."
            )
        gmt = load_gene_set(gene_sets)
    else:
        gmt = gene_sets

    # Compute UCell scores
    scores = _ucell_score(adata, gmt)

    # Store results
    if UNS_SPACET not in adata.uns:
        adata.uns[UNS_SPACET] = {}
    if adata.uns[UNS_SPACET].get(KEY_GENESET) is None:
        adata.uns[UNS_SPACET][KEY_GENESET] = scores
    else:
        existing = adata.uns[UNS_SPACET][KEY_GENESET]
        adata.uns[UNS_SPACET][KEY_GENESET] = pd.concat([existing, scores])

    return adata


def _ucell_score(
    adata: ad.AnnData,
    gene_sets: dict[str, list[str]],
    max_rank: int = 1500,
) -> pd.DataFrame:
    """Compute UCell gene set scores.

    Matches ``UCell::ScoreSignatures_UCell`` defaults (as called by SpaCET):
    genes are ranked per spot by decreasing expression (ties averaged),
    ranks are capped at ``max_rank`` (at most the number of genes), genes
    absent from the data are imputed at ``max_rank``, and for a signature of
    n genes with rank sum R::

        score = 1 - (R - n(n+1)/2) / (n * max_rank - n(n+1)/2)

    clipped at 0. Negative ("gene-") signatures are not supported.

    Parameters
    ----------
    adata : AnnData
        Data with counts in X.
    gene_sets : dict
        Gene set name -> list of gene symbols.
    max_rank : int
        UCell ``maxRank``.

    Returns
    -------
    pd.DataFrame : gene_sets x spots score matrix
    """
    X = adata.X
    gene_names = np.array(adata.var_names)
    spot_names = np.array(adata.obs_names)
    n_spots = X.shape[0]
    n_genes = X.shape[1]
    max_rank = min(max_rank, n_genes)

    too_long = [k for k, v in gene_sets.items() if len(v) > max_rank]
    if too_long:
        raise ValueError(
            f"Signatures {too_long} have more genes than maxRank={max_rank}."
        )

    # Rank genes per spot (descending, so highest expression = rank 1)
    X_dense = ensure_dense(X)

    from spatialgpu.core.backend import get_backend

    backend = get_backend()

    if backend.is_gpu_active:
        import cupy as cp

        from spatialgpu.core.gpu_ops import gpu_rankdata

        X_gpu = cp.asarray(X_dense.astype(np.float64))
        ranks = cp.asnumpy(n_genes + 1 - gpu_rankdata(X_gpu, method="average", axis=1))
    else:
        from scipy.stats import rankdata

        # rankdata along axis=1 gives ascending ranks per row
        # Invert so highest expression = rank 1
        ranks = np.apply_along_axis(
            lambda row: n_genes + 1 - rankdata(row, method="average"),
            axis=1,
            arr=X_dense,
        )
    ranks = np.minimum(ranks, max_rank)

    gene_index = {g: i for i, g in enumerate(gene_names)}
    results = {}
    for set_name, genes in gene_sets.items():
        n_set = len(genes)
        if n_set == 0:
            results[set_name] = np.zeros(n_spots)
            continue

        present = [gene_index[g] for g in genes if g in gene_index]
        n_missing = n_set - len(present)
        rank_sum = n_missing * max_rank + ranks[:, present].sum(axis=1)
        rank_sum_min = n_set * (n_set + 1) / 2
        scores = 1 - (rank_sum - rank_sum_min) / (n_set * max_rank - rank_sum_min)
        results[set_name] = np.maximum(scores, 0.0)

    score_df = pd.DataFrame(results, index=spot_names).T
    return score_df
