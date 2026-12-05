"""Tests for spatialgpu.io readers."""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest
from scipy import io as sio
from scipy import sparse

pytest.importorskip("scanpy")

GENES = ["GeneA", "GeneB", "GeneC"]
CELLS = ["aaa-1", "bbb-1", "ccc-1", "ddd-1"]
COUNTS = np.array([[1, 0, 3], [0, 2, 0], [4, 0, 1], [0, 0, 5]])  # cells x genes


def _write_10x_h5(path):
    import h5py

    m = sparse.csc_matrix(COUNTS.T)  # genes x cells, 10x convention
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g["barcodes"] = np.array(CELLS, dtype="S")
        g["data"] = m.data.astype(np.int32)
        g["indices"] = m.indices.astype(np.int64)
        g["indptr"] = m.indptr.astype(np.int64)
        g["shape"] = np.array(m.shape, dtype=np.int32)
        ft = g.create_group("features")
        ft["id"] = np.array(GENES, dtype="S")
        ft["name"] = np.array(GENES, dtype="S")
        ft["feature_type"] = np.array(["Gene Expression"] * 3, dtype="S")
        ft["genome"] = np.array(["Unknown"] * 3, dtype="S")
        ft["_all_tag_keys"] = np.array(["genome"], dtype="S")


def _write_mex(folder):
    folder.mkdir()
    with gzip.open(folder / "matrix.mtx.gz", "wb") as f:
        sio.mmwrite(f, sparse.coo_matrix(COUNTS.T))
    pd.DataFrame({"id": GENES, "name": GENES, "type": "Gene Expression"}).to_csv(
        folder / "features.tsv.gz", sep="\t", header=False, index=False
    )
    pd.Series(CELLS).to_csv(
        folder / "barcodes.tsv.gz", sep="\t", header=False, index=False
    )


def _cells_table(with_id=True, order=None):
    order = list(range(len(CELLS))) if order is None else order
    df = pd.DataFrame(
        {
            "cell_id": [CELLS[i] for i in order],
            "x_centroid": [10.0 * i for i in order],
            "y_centroid": [-5.0 * i for i in order],
            "area": [100.0 + i for i in order],
        }
    )
    return df if with_id else df.drop(columns="cell_id")


@pytest.fixture
def xenium_dir(tmp_path):
    """Standard Xenium layout: top-level .h5 next to the MEX folder."""
    _write_10x_h5(tmp_path / "cell_feature_matrix.h5")
    _write_mex(tmp_path / "cell_feature_matrix")
    _cells_table().to_csv(tmp_path / "cells.csv.gz", index=False)
    return tmp_path


def _check_counts(adata):
    assert list(adata.obs_names) == CELLS
    assert list(adata.var_names) == GENES
    np.testing.assert_array_equal(adata.X.toarray(), COUNTS)


class TestReadXenium:
    def test_standard_layout_reads_top_level_h5(self, xenium_dir):
        from spatialgpu.io import read_xenium

        adata = read_xenium(xenium_dir, cells_file="cells.csv.gz")
        _check_counts(adata)

    def test_mex_folder_only(self, tmp_path):
        from spatialgpu.io import read_xenium

        _write_mex(tmp_path / "cell_feature_matrix")
        adata = read_xenium(tmp_path, cells_file="cells.csv.gz")
        _check_counts(adata)

    def test_no_matrix_raises(self, tmp_path):
        from spatialgpu.io import read_xenium

        with pytest.raises(FileNotFoundError, match="cell_feature_matrix"):
            read_xenium(tmp_path)

    def test_cells_aligned_by_cell_id(self, xenium_dir):
        from spatialgpu.io import read_xenium

        _cells_table(order=[2, 0, 3, 1]).to_csv(
            xenium_dir / "cells.csv.gz", index=False
        )
        adata = read_xenium(xenium_dir, cells_file="cells.csv.gz")
        np.testing.assert_array_equal(
            adata.obsm["spatial"][:, 0], [0.0, 10.0, 20.0, 30.0]
        )
        np.testing.assert_array_equal(adata.obs["area"], [100.0, 101.0, 102.0, 103.0])

    def test_cells_without_id_and_wrong_row_count_raise(self, xenium_dir):
        from spatialgpu.io import read_xenium

        _cells_table(with_id=False).iloc[:3].to_csv(
            xenium_dir / "cells.csv.gz", index=False
        )
        with pytest.raises(ValueError, match="cell_id"):
            read_xenium(xenium_dir, cells_file="cells.csv.gz")

    def test_cells_missing_some_ids_raise(self, xenium_dir):
        from spatialgpu.io import read_xenium

        _cells_table().iloc[:3].to_csv(xenium_dir / "cells.csv.gz", index=False)
        with pytest.raises(ValueError, match="ddd-1"):
            read_xenium(xenium_dir, cells_file="cells.csv.gz")


def _counts_with_coords():
    return pd.DataFrame(
        {"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0], "G1": [0, 1, 2], "G2": [3, 0, 1]},
        index=pd.Index(["c0", "c1", "c2"], name="cell"),
    )


class TestReadSpatialTables:
    """H9: with coord_file=None, coordinates in the count table go to obsm."""

    def test_csv_coords_in_count_file(self, tmp_path):
        from spatialgpu.io import read_spatial_csv

        _counts_with_coords().to_csv(tmp_path / "counts.csv")
        adata = read_spatial_csv(tmp_path / "counts.csv")
        assert list(adata.var_names) == ["G1", "G2"]
        np.testing.assert_array_equal(
            adata.obsm["spatial"], [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
        )
        np.testing.assert_array_equal(adata.X.toarray(), [[0, 3], [1, 0], [2, 1]])

    def test_parquet_coords_in_count_file(self, tmp_path):
        pytest.importorskip("pyarrow")
        from spatialgpu.io import read_spatial_parquet

        _counts_with_coords().to_parquet(tmp_path / "counts.parquet")
        adata = read_spatial_parquet(tmp_path / "counts.parquet")
        assert list(adata.var_names) == ["G1", "G2"]
        np.testing.assert_array_equal(adata.obsm["spatial"][:, 0], [1.0, 2.0, 3.0])


class TestReadVisiumSpatialKey:
    """M12: obsm[spatial_key] is set for any key, from scanpy's obsm['spatial']."""

    @pytest.mark.parametrize("key", ["spatial", "xy"])
    def test_custom_spatial_key(self, monkeypatch, key):
        import anndata as ad
        import scanpy as sc

        from spatialgpu.io import read_visium

        fake = ad.AnnData(X=np.ones((3, 2)))
        fake.obsm["spatial"] = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        monkeypatch.setattr(sc, "read_visium", lambda *a, **k: fake.copy())
        adata = read_visium("unused", spatial_key=key)
        np.testing.assert_array_equal(adata.obsm[key], fake.obsm["spatial"])


class TestMissingCellsRaise:
    """M10: cells missing from metadata/coordinates raise instead of NaN coords."""

    @staticmethod
    def _counts():
        return pd.DataFrame(
            {"G1": [1, 2, 3], "G2": [0, 1, 0]},
            index=pd.Index(["c0", "c1", "c2"], name="cell"),
        )

    @staticmethod
    def _coords(cells):
        return pd.DataFrame(
            {"x": np.arange(len(cells), dtype=float), "y": np.zeros(len(cells))},
            index=pd.Index(cells, name="cell"),
        )

    def test_merscope_missing_metadata_cell(self, tmp_path):
        from spatialgpu.io import read_merscope

        self._counts().to_csv(tmp_path / "cell_by_gene.csv")
        meta = self._coords(["c0", "c1"]).rename(
            columns={"x": "center_x", "y": "center_y"}
        )
        meta.to_csv(tmp_path / "cell_metadata.csv")
        with pytest.raises(ValueError, match="c2"):
            read_merscope(tmp_path)

    def test_merscope_ambiguous_metadata_file(self, tmp_path):
        from spatialgpu.io import read_merscope

        self._counts().to_csv(tmp_path / "cell_by_gene.csv")
        for name in ("a_metadata.csv", "b_metadata.csv"):
            self._coords(["c0", "c1", "c2"]).to_csv(tmp_path / name)
        with pytest.raises(ValueError, match="metadata"):
            read_merscope(tmp_path)

    def test_csv_missing_coordinate_cell(self, tmp_path):
        from spatialgpu.io import read_spatial_csv

        self._counts().to_csv(tmp_path / "counts.csv")
        self._coords(["c0", "c2"]).to_csv(tmp_path / "coords.csv")
        with pytest.raises(ValueError, match="c1"):
            read_spatial_csv(
                tmp_path / "counts.csv", coord_file=tmp_path / "coords.csv"
            )

    def test_parquet_missing_coordinate_cell(self, tmp_path):
        pytest.importorskip("pyarrow")
        from spatialgpu.io import read_spatial_parquet

        self._counts().to_parquet(tmp_path / "counts.parquet")
        self._coords(["c1", "c2"]).to_parquet(tmp_path / "coords.parquet")
        with pytest.raises(ValueError, match="c0"):
            read_spatial_parquet(
                tmp_path / "counts.parquet", coord_file=tmp_path / "coords.parquet"
            )


class TestReadCosmx:
    """M11: coordinates from the metadata file, background cells dropped."""

    @staticmethod
    def _write(tmp_path, drop_meta_cell=False):
        expr = pd.DataFrame(
            {
                "fov": [1, 1, 1, 2, 2],
                "cell_ID": [0, 1, 2, 0, 1],  # cell_ID 0 = background
                "GeneA": [9, 1, 2, 8, 3],
                "GeneB": [9, 0, 4, 8, 5],
            }
        )
        meta = pd.DataFrame(
            {
                "fov": [1, 1, 2],
                "cell_ID": [1, 2, 1],
                "CenterX_global_px": [10.0, 20.0, 30.0],
                "CenterY_global_px": [11.0, 21.0, 31.0],
                "Area": [100, 120, 90],
            }
        )
        if drop_meta_cell:
            meta = meta.iloc[:2]
        expr.to_csv(tmp_path / "Run1_exprMat_file.csv", index=False)
        meta.to_csv(tmp_path / "Run1_metadata_file.csv", index=False)

    def test_coordinates_and_ids(self, tmp_path):
        from spatialgpu.io import read_cosmx

        self._write(tmp_path)
        adata = read_cosmx(tmp_path)
        assert list(adata.obs_names) == ["1_1", "1_2", "2_1"]
        np.testing.assert_array_equal(
            adata.obsm["spatial"], [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]]
        )
        np.testing.assert_array_equal(adata.X.toarray(), [[1, 0], [2, 4], [3, 5]])
        assert list(adata.obs["Area"]) == [100, 120, 90]

    def test_fov_filter(self, tmp_path):
        from spatialgpu.io import read_cosmx

        self._write(tmp_path)
        adata = read_cosmx(tmp_path, fov=2)
        assert list(adata.obs_names) == ["2_1"]

    def test_missing_metadata_cell_raises(self, tmp_path):
        from spatialgpu.io import read_cosmx

        self._write(tmp_path, drop_meta_cell=True)
        with pytest.raises(ValueError, match="2_1"):
            read_cosmx(tmp_path)
