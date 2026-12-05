"""Tests for spatialgpu.io writers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("anndata")


@pytest.fixture
def adata():
    import anndata as ad

    a = ad.AnnData(
        X=np.arange(8.0).reshape(4, 2),
        obs=pd.DataFrame(
            {"cluster": ["a", "b", "a", "b"]}, index=[f"c{i}" for i in range(4)]
        ),
        var=pd.DataFrame(index=["g0", "g1"]),
    )
    a.obsm["spatial"] = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    return a


class TestExportToSpatialData:
    """H8: export_to_spatialdata used to crash on every call."""

    def test_table_linked_to_shapes(self, adata):
        sd = pytest.importorskip("spatialdata")
        from spatialgpu.io import export_to_spatialdata

        sdata = export_to_spatialdata(adata)
        assert set(sdata.shapes) == {"cells"} and set(sdata.tables) == {"table"}
        shapes = sdata.shapes["cells"]
        np.testing.assert_array_equal(
            np.c_[shapes.geometry.x, shapes.geometry.y], adata.obsm["spatial"]
        )
        _, table = sd.join_spatialelement_table(
            sdata=sdata, spatial_element_names="cells", table_name="table", how="left"
        )
        assert list(table.obs_names) == list(adata.obs_names)
        np.testing.assert_array_equal(np.asarray(table.X), adata.X)

    def test_input_adata_not_modified(self, adata):
        pytest.importorskip("spatialdata")
        from spatialgpu.io import export_to_spatialdata

        obs_before = adata.obs.copy()
        export_to_spatialdata(adata)
        pd.testing.assert_frame_equal(adata.obs, obs_before)

    def test_without_coordinates_table_only(self, adata):
        pytest.importorskip("spatialdata")
        from spatialgpu.io import export_to_spatialdata

        del adata.obsm["spatial"]
        sdata = export_to_spatialdata(adata)
        assert set(sdata.tables) == {"table"} and len(sdata.shapes) == 0

    def test_image_and_masks(self, adata):
        pytest.importorskip("spatialdata")
        from spatialgpu.io import export_to_spatialdata

        image = np.random.default_rng(0).random((8, 8))
        masks = np.zeros((8, 8), dtype=np.int32)
        masks[2:4, 2:4] = 1
        sdata = export_to_spatialdata(adata, image=image, masks=masks)
        assert sdata.images["image"].shape == (1, 8, 8)
        np.testing.assert_array_equal(np.asarray(sdata.labels["masks"]), masks)


class TestWriteSpatialCsvDims:
    """L4: coordinates with 1 or 4+ columns used to crash."""

    @pytest.mark.parametrize(
        "n_dims, cols",
        [
            (1, ["x"]),
            (2, ["x", "y"]),
            (3, ["x", "y", "z"]),
            (4, [f"dim_{i}" for i in range(4)]),
        ],
    )
    def test_any_number_of_dims(self, adata, tmp_path, n_dims, cols):
        from spatialgpu.io import write_spatial_csv

        adata.obsm["spatial"] = np.arange(4.0 * n_dims).reshape(4, n_dims)
        write_spatial_csv(adata, tmp_path, prefix="s")
        got = pd.read_csv(tmp_path / "s_coordinates.csv", index_col=0)
        assert list(got.columns) == cols
        np.testing.assert_array_equal(got.values, adata.obsm["spatial"])
