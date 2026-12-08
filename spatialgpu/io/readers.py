"""
Data readers for various spatial omics platforms.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from spatialgpu.core._deprecation import warn_ignored
from spatialgpu.deconvolution._keys import UNS_TRANSCRIPTS_FILE

if TYPE_CHECKING:
    import anndata as ad
    import numpy as np


def read_visium(
    path: str | Path,
    count_file: str = "filtered_feature_bc_matrix.h5",
    spatial_key: str = "spatial",
    library_id: str | None = None,
) -> ad.AnnData:
    """
    Read 10x Genomics Visium data.

    Parameters
    ----------
    path
        Path to Visium output directory.
    count_file
        Name of count matrix file.
    spatial_key
        Key for spatial coordinates in obsm.
    library_id
        Library ID for the sample.

    Returns
    -------
    AnnData
        Annotated data object with spatial coordinates.

    Examples
    --------
    >>> adata = sp.io.read_visium("path/to/visium_output")
    """
    import scanpy as sc

    path = Path(path)

    # Use scanpy's built-in reader
    adata = sc.read_visium(path, count_file=count_file, library_id=library_id)

    # scanpy stores pixel coordinates in obsm["spatial"]; expose them under
    # the requested key
    if spatial_key not in adata.obsm and "spatial" in adata.obsm:
        adata.obsm[spatial_key] = adata.obsm["spatial"]

    return adata


def read_xenium(
    path: str | Path,
    cells_file: str = "cells.parquet",
    transcripts_file: str = "transcripts.parquet",
    cell_feature_matrix: str = "cell_feature_matrix",
    spatial_key: str = "spatial",
) -> ad.AnnData:
    """
    Read 10x Genomics Xenium data.

    Parameters
    ----------
    path
        Path to Xenium output directory.
    cells_file
        Name of cells file.
    transcripts_file
        Name of transcripts file.
    cell_feature_matrix
        Name of cell feature matrix directory.
    spatial_key
        Key for spatial coordinates.

    Returns
    -------
    AnnData
        Annotated data object.

    Examples
    --------
    >>> adata = sp.io.read_xenium("path/to/xenium_output")
    """
    import scanpy as sc

    path = Path(path)

    # Read cell feature matrix: Xenium writes <name>.h5 at the top level and
    # the same counts as a MEX folder <name>/ (matrix.mtx.gz, ...).
    h5_path = path / f"{cell_feature_matrix}.h5"
    mex_path = path / cell_feature_matrix
    if h5_path.exists():
        adata = sc.read_10x_h5(h5_path)
    elif (mex_path / "matrix.mtx.gz").exists():
        adata = sc.read_10x_mtx(mex_path)
    else:
        raise FileNotFoundError(
            f"No cell feature matrix in {path}: expected {h5_path.name} or "
            f"{mex_path.name}/matrix.mtx.gz"
        )

    # Read cell metadata
    cells_path = path / cells_file
    if cells_path.exists():
        if cells_path.suffix == ".parquet":
            cells = pd.read_parquet(cells_path)
        else:
            cells = pd.read_csv(cells_path)

        # Match cell IDs
        if "cell_id" in cells.columns:
            cells = cells.set_index(cells["cell_id"].astype(str)).drop(
                columns="cell_id"
            )
            missing = adata.obs_names.difference(cells.index)
            if len(missing) > 0:
                raise ValueError(
                    f"{len(missing)} cells in the matrix are missing from "
                    f"{cells_file}, e.g. {list(missing[:3])}."
                )
            cells = cells.loc[adata.obs_names]
        elif len(cells) != adata.n_obs:
            raise ValueError(
                f"{cells_file} has no cell_id column and {len(cells)} rows for "
                f"{adata.n_obs} cells; cannot match cells to the matrix."
            )

        # Add spatial coordinates
        coord_cols = ["x_centroid", "y_centroid"]
        if all(c in cells.columns for c in coord_cols):
            adata.obsm[spatial_key] = cells[coord_cols].values

        # Add other metadata
        for col in cells.columns:
            if col not in coord_cols:
                adata.obs[col] = cells[col].values

    # Store transcripts path for later use
    adata.uns[UNS_TRANSCRIPTS_FILE] = str(path / transcripts_file)

    return adata


def read_cosmx(
    path: str | Path,
    fov: int | list[int] | None = None,
    spatial_key: str = "spatial",
) -> ad.AnnData:
    """
    Read NanoString CosMx data.

    Parameters
    ----------
    path
        Path to CosMx output directory.
    fov
        Field of view(s) to load. If None, load all.
    spatial_key
        Key for spatial coordinates.

    Returns
    -------
    AnnData
        Annotated data object.

    Examples
    --------
    >>> adata = sp.io.read_cosmx("path/to/cosmx_output")
    >>> adata = sp.io.read_cosmx("path/to/cosmx_output", fov=[1, 2, 3])
    """
    import anndata as ad
    from scipy import sparse

    path = Path(path)

    # Find expression matrix
    expr_files = list(path.glob("*exprMat*.csv")) + list(path.glob("*exprMat*.parquet"))
    if not expr_files:
        raise FileNotFoundError(f"No expression matrix found in {path}")

    # Read expression matrix
    expr_file = expr_files[0]
    if expr_file.suffix == ".parquet":
        expr_df = pd.read_parquet(expr_file)
    else:
        expr_df = pd.read_csv(expr_file)

    # Filter by FOV if specified
    if fov is not None:
        if isinstance(fov, int):
            fov = [fov]
        expr_df = expr_df[expr_df["fov"].isin(fov)]

    # cell_ID 0 collects transcripts outside any cell: not a cell
    expr_df = expr_df[expr_df["cell_ID"] != 0]

    # Cells are identified by (fov, cell_ID); cell_ID restarts in every FOV
    cell_ids = pd.Index(
        expr_df["fov"].astype(str) + "_" + expr_df["cell_ID"].astype(str)
    )

    id_cols = [
        "cell_ID",
        "fov",
        "CenterX_local_px",
        "CenterY_local_px",
        "CenterX_global_px",
        "CenterY_global_px",
    ]
    gene_cols = [
        c for c in expr_df.columns if c not in id_cols and c not in ["cell", "Cell"]
    ]

    adata = ad.AnnData(
        X=sparse.csr_matrix(expr_df[gene_cols].values),
        obs=pd.DataFrame(index=cell_ids),
        var=pd.DataFrame(index=gene_cols),
    )

    # Cell metadata (coordinates, area, ...) live in *metadata_file.csv
    meta_files = sorted(path.glob("*metadata_file*.csv"))
    if len(meta_files) > 1:
        raise ValueError(
            f"Several metadata files match in {path}: {[f.name for f in meta_files]}"
        )
    if meta_files:
        meta = pd.read_csv(meta_files[0])
        meta.index = meta["fov"].astype(str) + "_" + meta["cell_ID"].astype(str)
        meta = _align_cells(meta, cell_ids, meta_files[0].name)
        meta_cols = meta
    else:
        meta_cols = expr_df.set_index(cell_ids)

    for col in meta_cols.columns:
        if col in gene_cols:
            continue
        adata.obs[col] = meta_cols[col].values

    # Spatial coordinates (global preferred)
    for x_col, y_col in [
        ("CenterX_global_px", "CenterY_global_px"),
        ("CenterX_local_px", "CenterY_local_px"),
    ]:
        if x_col in meta_cols.columns and y_col in meta_cols.columns:
            adata.obsm[spatial_key] = meta_cols[[x_col, y_col]].to_numpy(dtype=float)
            break

    return adata


def read_merscope(
    path: str | Path,
    region: str | None = None,
    spatial_key: str = "spatial",
) -> ad.AnnData:
    """
    Read Vizgen MERSCOPE/MERFISH data.

    Parameters
    ----------
    path
        Path to MERSCOPE output directory.
    region
        Deprecated and ignored; passing it warns.
        Specific region to load.
    spatial_key
        Key for spatial coordinates.

    Returns
    -------
    AnnData
        Annotated data object.

    Examples
    --------
    >>> adata = sp.io.read_merscope("path/to/merscope_output")
    """
    warn_ignored("read_merscope", "region", region, None)
    import anndata as ad
    from scipy import sparse

    path = Path(path)

    # Find cell-by-gene matrix
    matrix_file = path / "cell_by_gene.csv"
    if not matrix_file.exists():
        matrix_files = list(path.glob("*cell_by_gene*.csv"))
        if matrix_files:
            matrix_file = matrix_files[0]
        else:
            raise FileNotFoundError(f"No cell-by-gene matrix found in {path}")

    # Read matrix
    df = pd.read_csv(matrix_file, index_col=0)

    # Find metadata
    meta_file = path / "cell_metadata.csv"
    if not meta_file.exists():
        meta_files = sorted(path.glob("*metadata*.csv"))
        if len(meta_files) > 1:
            raise ValueError(
                f"Several metadata files match in {path}: "
                f"{[f.name for f in meta_files]}; expected cell_metadata.csv."
            )
        meta_file = meta_files[0] if meta_files else None

    # Create AnnData
    X = df.values
    cell_ids = df.index.astype(str)
    gene_names = df.columns.tolist()

    adata = ad.AnnData(
        X=sparse.csr_matrix(X),
        obs=pd.DataFrame(index=cell_ids),
        var=pd.DataFrame(index=gene_names),
    )

    # Add metadata
    if meta_file is not None and meta_file.exists():
        meta_df = pd.read_csv(meta_file, index_col=0)
        meta_df.index = meta_df.index.astype(str)

        meta_df = _align_cells(meta_df, cell_ids, meta_file.name)

        for col in meta_df.columns:
            adata.obs[col] = meta_df[col].values

        # Extract spatial coordinates
        coord_cols = [
            ("center_x", "center_y"),
            ("x", "y"),
            ("X", "Y"),
        ]
        for x_col, y_col in coord_cols:
            if x_col in meta_df.columns and y_col in meta_df.columns:
                adata.obsm[spatial_key] = meta_df[[x_col, y_col]].values
                break

    return adata


def _align_cells(table: pd.DataFrame, cell_ids, source: str) -> pd.DataFrame:
    """Reorder ``table`` rows to ``cell_ids``; raise if any cell is missing.

    reindex alone would silently give missing cells NaN metadata/coordinates.
    """
    cell_ids = pd.Index(cell_ids).astype(str)
    missing = cell_ids.difference(table.index)
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} cells are missing from {source}, "
            f"e.g. {list(missing[:3])}."
        )
    return table.loc[cell_ids]


def _pop_coords(
    counts_df: pd.DataFrame, x_col: str, y_col: str
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Split x/y columns out of a count table (coordinates are not genes)."""
    if x_col in counts_df.columns and y_col in counts_df.columns:
        coords = counts_df[[x_col, y_col]].to_numpy(dtype=float)
        return counts_df.drop(columns=[x_col, y_col]), coords
    return counts_df, None


def read_spatial_csv(
    count_file: str | Path,
    coord_file: str | Path | None = None,
    gene_col: str = "gene",
    x_col: str = "x",
    y_col: str = "y",
    cell_col: str | None = None,
    spatial_key: str = "spatial",
) -> ad.AnnData:
    """
    Read spatial data from CSV files.

    Parameters
    ----------
    count_file
        Path to count matrix CSV (cells x genes).
    coord_file
        Path to coordinates CSV. If None, assumes coordinates in count_file.
    gene_col
        Deprecated and ignored; passing it warns.
        Column name for genes (if long format).
    x_col
        Column name for x coordinates.
    y_col
        Column name for y coordinates.
    cell_col
        Deprecated and ignored; passing it warns.
        Column name for cell IDs.
    spatial_key
        Key for spatial coordinates.

    Returns
    -------
    AnnData
        Annotated data object.

    Examples
    --------
    >>> adata = sp.io.read_spatial_csv(
    ...     "counts.csv", coord_file="coordinates.csv"
    ... )
    """
    warn_ignored("read_spatial_csv", "gene_col", gene_col, "gene")
    warn_ignored("read_spatial_csv", "cell_col", cell_col, None)
    import anndata as ad
    from scipy import sparse

    # Read count data
    counts_df = pd.read_csv(count_file, index_col=0)

    # Without a coordinate file, coordinates live in the count table
    coords = None
    if coord_file is None:
        counts_df, coords = _pop_coords(counts_df, x_col, y_col)

    # Create AnnData
    adata = ad.AnnData(
        X=sparse.csr_matrix(counts_df.values),
        obs=pd.DataFrame(index=counts_df.index.astype(str)),
        var=pd.DataFrame(index=counts_df.columns.tolist()),
    )
    if coords is not None:
        adata.obsm[spatial_key] = coords

    # Read coordinates
    if coord_file is not None:
        coord_df = pd.read_csv(coord_file, index_col=0)
        coord_df.index = coord_df.index.astype(str)
        coord_df = _align_cells(coord_df, adata.obs_names, Path(coord_file).name)

        adata.obsm[spatial_key] = coord_df[[x_col, y_col]].values

    return adata


def read_spatial_parquet(
    count_file: str | Path,
    coord_file: str | Path | None = None,
    x_col: str = "x",
    y_col: str = "y",
    spatial_key: str = "spatial",
) -> ad.AnnData:
    """
    Read spatial data from Parquet files.

    Parameters
    ----------
    count_file
        Path to count matrix Parquet file.
    coord_file
        Path to coordinates Parquet file.
    x_col
        Column name for x coordinates.
    y_col
        Column name for y coordinates.
    spatial_key
        Key for spatial coordinates.

    Returns
    -------
    AnnData
        Annotated data object.

    Examples
    --------
    >>> adata = sp.io.read_spatial_parquet("counts.parquet", "coords.parquet")
    """
    import anndata as ad
    from scipy import sparse

    # Read count data
    counts_df = pd.read_parquet(count_file)
    if counts_df.index.name is None:
        counts_df = counts_df.set_index(counts_df.columns[0])

    # Without a coordinate file, coordinates live in the count table
    coords = None
    if coord_file is None:
        counts_df, coords = _pop_coords(counts_df, x_col, y_col)

    # Create AnnData
    adata = ad.AnnData(
        X=sparse.csr_matrix(counts_df.values),
        obs=pd.DataFrame(index=counts_df.index.astype(str)),
        var=pd.DataFrame(index=counts_df.columns.tolist()),
    )
    if coords is not None:
        adata.obsm[spatial_key] = coords

    # Read coordinates
    if coord_file is not None:
        coord_df = pd.read_parquet(coord_file)
        if coord_df.index.name is None:
            coord_df = coord_df.set_index(coord_df.columns[0])
        coord_df.index = coord_df.index.astype(str)
        coord_df = _align_cells(coord_df, adata.obs_names, Path(coord_file).name)

        adata.obsm[spatial_key] = coord_df[[x_col, y_col]].values

    return adata
