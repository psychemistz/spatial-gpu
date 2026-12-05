"""
Data writers for spatial omics data.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import anndata as ad
    import spatialdata as sd


def write_anndata(
    adata: ad.AnnData,
    path: str | Path,
    compression: str = "gzip",
) -> None:
    """
    Write AnnData to h5ad file.

    Parameters
    ----------
    adata
        Annotated data object.
    path
        Output path.
    compression
        Compression method.

    Examples
    --------
    >>> sp.io.write_anndata(adata, "output.h5ad")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path, compression=compression)


def write_spatial_csv(
    adata: ad.AnnData,
    output_dir: str | Path,
    prefix: str = "spatial",
    spatial_key: str = "spatial",
) -> None:
    """
    Write spatial data to CSV files.

    Creates:
    - {prefix}_counts.csv: Count matrix
    - {prefix}_coordinates.csv: Spatial coordinates
    - {prefix}_metadata.csv: Cell metadata

    Parameters
    ----------
    adata
        Annotated data object.
    output_dir
        Output directory.
    prefix
        Filename prefix.
    spatial_key
        Key for spatial coordinates.

    Examples
    --------
    >>> sp.io.write_spatial_csv(adata, "output/", prefix="my_sample")
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write count matrix
    if hasattr(adata.X, "toarray"):
        X = adata.X.toarray()
    else:
        X = adata.X

    counts_df = pd.DataFrame(
        X,
        index=adata.obs_names,
        columns=adata.var_names,
    )
    counts_df.to_csv(output_dir / f"{prefix}_counts.csv")

    # Write coordinates
    if spatial_key in adata.obsm:
        coords = np.asarray(adata.obsm[spatial_key])
        n_dims = coords.shape[1]
        coords_df = pd.DataFrame(
            coords,
            index=adata.obs_names,
            columns=(
                ["x", "y", "z"][:n_dims]
                if n_dims <= 3
                else [f"dim_{i}" for i in range(n_dims)]
            ),
        )
        coords_df.to_csv(output_dir / f"{prefix}_coordinates.csv")

    # Write metadata
    if len(adata.obs.columns) > 0:
        adata.obs.to_csv(output_dir / f"{prefix}_metadata.csv")


def export_to_spatialdata(
    adata: ad.AnnData,
    spatial_key: str = "spatial",
    image: any | None = None,
    masks: any | None = None,
) -> sd.SpatialData:
    """
    Export to SpatialData format.

    Parameters
    ----------
    adata
        Annotated data object.
    spatial_key
        Key for spatial coordinates.
    image
        Optional image, shape (y, x) or (c, y, x).
    masks
        Optional segmentation masks (integer labels), shape (y, x).

    Returns
    -------
    SpatialData
        SpatialData object with table "table". With coordinates, cells are
        point shapes "cells" (radius 1 coordinate unit) annotated by the
        table; optional image "image" and labels "masks".

    Examples
    --------
    >>> sdata = sp.io.export_to_spatialdata(adata)
    """
    try:
        import spatialdata as sd
        from spatialdata.models import ShapesModel, TableModel
    except ImportError:
        raise ImportError(
            "spatialdata not installed. Install with: pip install spatialdata"
        ) from None

    import geopandas as gpd
    from shapely.geometry import Point

    shapes, tables, images, labels = {}, {}, {}, {}

    # Copy so the caller's obs is not modified by the annotation columns
    table = adata.copy()
    if spatial_key in adata.obsm:
        # Cells as point shapes. ShapesModel requires a radius for points;
        # 1 coordinate unit is used (no spot size is known here).
        coords = np.asarray(adata.obsm[spatial_key])[:, :2]
        shapes["cells"] = ShapesModel.parse(
            gpd.GeoDataFrame(
                {"radius": np.ones(len(coords))},
                geometry=[Point(x, y) for x, y in coords],
                index=pd.Index(adata.obs_names, name="cell_id"),
            )
        )
        # Link each table row to its shape: region names the element,
        # instance_key matches the shapes index
        table.obs["region"] = pd.Categorical(["cells"] * table.n_obs)
        table.obs["cell_id"] = adata.obs_names.to_numpy()
        tables["table"] = TableModel.parse(
            table, region="cells", region_key="region", instance_key="cell_id"
        )
    else:
        tables["table"] = TableModel.parse(table)

    if image is not None:
        from spatialdata.models import Image2DModel

        img = np.asarray(image)
        if img.ndim == 2:  # (y, x) -> (c, y, x)
            img = img[np.newaxis]
        images["image"] = Image2DModel.parse(img, dims=("c", "y", "x"))

    if masks is not None:
        from spatialdata.models import Labels2DModel

        labels["masks"] = Labels2DModel.parse(np.asarray(masks), dims=("y", "x"))

    return sd.SpatialData(shapes=shapes, tables=tables, images=images, labels=labels)
