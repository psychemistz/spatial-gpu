"""Synthetic Visium dataset with known cell-type fractions.

Spots are Poisson draws from mixtures of the bundled comb-reference
profiles (12 major lineages) plus a malignant profile built from the
TCGA BRCA expression signature, laid out on a Visium hex grid.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as sio
from scipy import sparse


def make_truth(n_rows: int = 16, n_cols: int = 16, seed: int = 0) -> pd.DataFrame:
    """Ground-truth fractions (cell types x spot IDs "{row}x{col}")."""
    from spatialgpu.deconvolution.reference import load_comb_ref

    rng = np.random.default_rng(seed)
    lineages = list(load_comb_ref()["lineageTree"].keys())
    rows, cols = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    rows, cols = rows.ravel(), rows.ravel() * 0 + cols.ravel()
    cols = 2 * cols + (rows % 2)  # Visium hex layout: col parity follows row
    # Malignant content: a tumour blob in one corner of the section
    d = np.hypot(rows / n_rows, cols / (2 * n_cols))
    mal = np.clip(1.1 - 1.6 * d, 0, 0.9) * rng.uniform(0.8, 1.0, rows.size)
    non_mal = rng.dirichlet(np.full(len(lineages), 0.6), rows.size).T
    frac = np.vstack([mal, non_mal * (1 - mal)])
    spots = [f"{r}x{c}" for r, c in zip(rows, cols)]
    return pd.DataFrame(frac, index=["Malignant", *lineages], columns=spots)


def make_counts(truth: pd.DataFrame, depth: int = 8000, seed: int = 0) -> pd.DataFrame:
    """Poisson counts (genes x spots) for the given fractions."""
    from spatialgpu.deconvolution.reference import (
        load_cancer_dictionary,
        load_comb_ref,
    )

    rng = np.random.default_rng(seed)
    ref = load_comb_ref()["refProfiles"]
    lineages = list(truth.index[1:])
    profiles = ref[lineages].clip(lower=0)
    sig = load_cancer_dictionary()["expr"]["TCGA_BRCA"].reindex(profiles.index)
    mal = profiles.mean(axis=1) * np.exp2(sig.fillna(0).clip(-4, 4))
    profiles.insert(0, "Malignant", mal)
    profiles = profiles / profiles.sum(axis=0)
    mix = profiles.values @ truth.values
    counts = rng.poisson(mix * depth).astype(np.float64)
    return pd.DataFrame(counts, index=profiles.index, columns=truth.columns)


def write_visium_dir(counts: pd.DataFrame, path: Path) -> Path:
    """Write a minimal Space Ranger output folder for create_spacet_object_10x."""
    mtx_dir = path / "filtered_feature_bc_matrix"
    spatial_dir = path / "spatial"
    mtx_dir.mkdir(parents=True)
    spatial_dir.mkdir()

    barcodes = [f"BC{i:05d}-1" for i in range(counts.shape[1])]
    with gzip.open(mtx_dir / "matrix.mtx.gz", "wb") as f:
        sio.mmwrite(f, sparse.coo_matrix(counts.values))
    pd.DataFrame(
        {"id": counts.index, "name": counts.index, "type": "Gene Expression"}
    ).to_csv(mtx_dir / "features.tsv.gz", sep="\t", header=False, index=False)
    pd.Series(barcodes).to_csv(
        mtx_dir / "barcodes.tsv.gz", sep="\t", header=False, index=False
    )

    rc = np.array([s.split("x") for s in counts.columns], dtype=int)
    pd.DataFrame(
        {
            "barcode": barcodes,
            "in_tissue": 1,
            "array_row": rc[:, 0],
            "array_col": rc[:, 1],
            "pxl_row": rc[:, 0] * 100,
            "pxl_col": rc[:, 1] * 50,
        }
    ).to_csv(spatial_dir / "tissue_positions_list.csv", header=False, index=False)
    with open(spatial_dir / "scalefactors_json.json", "w") as f:
        json.dump({"tissue_hires_scalef": 0.2, "tissue_lowres_scalef": 0.05}, f)
    return path


def add_subclones(
    counts: pd.DataFrame,
    spots: list[str],
    n_genes: int = 100,
    fold: float = 10.0,
    rank_start: int = 200,
    seed: int = 0,
) -> tuple[pd.DataFrame, list[str]]:
    """Split ``spots`` into two subclones of equal size, each with its own
    block of ``n_genes`` genes boosted ``fold`` x (extra Poisson counts).

    The blocks are consecutive genes ranked from ``rank_start`` by mean over
    ``spots``: the very top genes would inflate library size, and their
    spot-to-spot mixture variance would hide the shift. Symmetric blocks keep
    both subclones equally "malignant" to Stage 1.

    Returns (new counts, spots of the second subclone = first half of spots).
    """
    rng = np.random.default_rng(seed)
    out = counts.copy()
    half = len(spots) // 2
    second, first = list(spots[:half]), list(spots[half:])
    ranked = out[spots].mean(axis=1).sort_values(ascending=False, kind="stable")
    blocks = (
        ranked.index[rank_start : rank_start + n_genes],
        ranked.index[rank_start + n_genes : rank_start + 2 * n_genes],
    )
    for block, cells in zip(blocks, (second, first)):
        base = out.loc[block, cells].to_numpy()
        out.loc[block, cells] = base + rng.poisson(base * (fold - 1))
    return out, second
