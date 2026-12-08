"""Tests for cell segmentation."""

import numpy as np
import pytest


class TestSegmentationResult:
    """Tests for SegmentationResult class."""

    def test_from_masks(self):
        """Test creating result from masks."""
        from spatialgpu.segmentation.core import SegmentationResult

        # Create simple mask
        masks = np.array(
            [
                [0, 1, 1, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 2],
                [0, 0, 2, 2],
            ]
        )

        result = SegmentationResult.from_masks(masks)

        assert result.n_cells == 2
        assert len(result.cell_ids) == 2
        assert 1 in result.cell_ids
        assert 2 in result.cell_ids
        assert len(result.centroids) == 2
        assert len(result.areas) == 2


class TestSegmentationUtils:
    """Tests for segmentation utility functions."""

    def test_compute_centroids(self):
        """Test centroid computation."""
        from spatialgpu.segmentation.utils import compute_centroids

        masks = np.array(
            [
                [0, 1, 1, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
                [2, 2, 0, 0],
            ]
        )

        centroids = compute_centroids(masks)

        assert centroids.shape == (2, 2)
        # Cell 1 centroid should be around (0.5, 1.5)
        assert np.allclose(centroids[0], [0.5, 1.5], atol=0.1)

    def test_compute_areas(self):
        """Test area computation."""
        from spatialgpu.segmentation.utils import compute_areas

        masks = np.array(
            [
                [0, 1, 1, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
                [2, 2, 0, 0],
            ]
        )

        areas = compute_areas(masks)

        assert len(areas) == 2
        assert areas[0] == 4  # Cell 1 has 4 pixels
        assert areas[1] == 2  # Cell 2 has 2 pixels

    def test_compute_boundaries(self):
        """Test boundary computation."""
        from spatialgpu.segmentation.utils import compute_boundaries

        masks = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 1, 1, 1, 0],
                [0, 1, 1, 1, 0],
                [0, 0, 0, 0, 0],
            ]
        )

        boundaries = compute_boundaries(masks)

        # Should have boundaries only at edges of cell 1
        assert boundaries.dtype == bool
        # Interior pixel should not be boundary
        assert not boundaries[2, 2]
        # Edge pixels should be boundaries
        assert boundaries[1, 1] or boundaries[1, 2]

    def test_filter_by_size(self):
        """Test size filtering."""
        from spatialgpu.segmentation.utils import filter_by_size

        masks = np.array(
            [
                [1, 1, 0, 2],
                [1, 1, 0, 0],
                [1, 1, 3, 3],
                [1, 1, 3, 3],
            ]
        )  # Cell 1: 8px, Cell 2: 1px, Cell 3: 4px

        filtered = filter_by_size(masks, min_size=2)

        # Cell 2 (1px) should be removed - its location should now be 0
        assert filtered[0, 3] == 0
        # Two cells should remain (plus background)
        assert len(np.unique(filtered)) == 3  # 0, plus 2 cells
        # Total non-zero pixels should be 8 + 4 = 12 (cells 1 and 3)
        assert np.sum(filtered > 0) == 12

    def test_remove_edge_cells(self):
        """Test edge cell removal."""
        from spatialgpu.segmentation.utils import remove_edge_cells

        masks = np.array(
            [
                [1, 1, 0, 0, 2],
                [1, 1, 3, 3, 2],
                [0, 0, 3, 3, 0],
                [0, 0, 3, 3, 0],
                [4, 4, 0, 0, 5],
            ]
        )

        filtered = remove_edge_cells(masks)

        # Only cell 3 (center) should remain
        unique = np.unique(filtered)
        assert len(unique) == 2  # 0 and cell 3
        assert 3 in unique


class TestSegmentationMetrics:
    """Tests for segmentation evaluation metrics."""

    def test_perfect_match(self):
        """Test metrics for perfect prediction."""
        from spatialgpu.segmentation.evaluation import compute_segmentation_metrics

        masks = np.array(
            [
                [0, 1, 1, 0],
                [0, 1, 1, 0],
                [2, 2, 0, 0],
                [2, 2, 0, 0],
            ]
        )

        metrics = compute_segmentation_metrics(masks, masks)

        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.f1 == 1.0
        assert metrics.iou == 1.0

    def test_no_overlap(self):
        """Test metrics for no overlap."""
        from spatialgpu.segmentation.evaluation import compute_segmentation_metrics

        pred = np.array(
            [
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ]
        )

        gt = np.array(
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 2, 2],
                [0, 0, 2, 2],
            ]
        )

        metrics = compute_segmentation_metrics(pred, gt)

        assert metrics.n_true_positive == 0
        assert metrics.n_false_positive == 1
        assert metrics.n_false_negative == 1

    def test_partial_overlap(self):
        """Test metrics for partial overlap."""
        from spatialgpu.segmentation.evaluation import compute_segmentation_metrics

        pred = np.array(
            [
                [0, 1, 1, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ]
        )

        gt = np.array(
            [
                [0, 1, 1, 1],
                [0, 1, 1, 1],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ]
        )

        metrics = compute_segmentation_metrics(pred, gt, iou_threshold=0.5)

        # IoU = 4 / 6 = 0.67, should match
        assert metrics.n_true_positive == 1


class TestMetricsThresholdEdgeCases:
    """Greedy matching must terminate for any iou_threshold (H11)."""

    @staticmethod
    def _call_with_alarm(seconds, fn, *args, **kwargs):
        # A hang cannot fail an assert, so bound the call with SIGALRM.
        import signal

        def _timeout(signum, frame):
            raise TimeoutError(f"call did not return within {seconds}s")

        old = signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(seconds)
        try:
            return fn(*args, **kwargs)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

    def test_zero_threshold_returns(self):
        from spatialgpu.segmentation.evaluation import compute_segmentation_metrics

        masks = np.zeros((20, 20), dtype=int)
        masks[2:6, 2:6] = 1
        masks[10:15, 10:15] = 2
        metrics = self._call_with_alarm(
            10, compute_segmentation_metrics, masks, masks, iou_threshold=0.0
        )
        assert metrics.n_true_positive == 2
        assert metrics.precision == 1.0


class TestSegmentTiledValidation:
    """segment_tiled rejects overlap >= tile_size instead of failing silently (H14)."""

    @staticmethod
    def _stub_model():
        from scipy import ndimage

        from spatialgpu.segmentation.core import (
            BaseSegmentationModel,
            SegmentationResult,
        )

        class Threshold(BaseSegmentationModel):
            name = "threshold"

            def segment(self, image, diameter=None, **kwargs):
                labels, _ = ndimage.label(image > 0)
                return SegmentationResult.from_masks(labels, model_name=self.name)

        return Threshold(device="cpu")

    @staticmethod
    def _image():
        img = np.zeros((64, 64))
        img[20:30, 20:30] = 1.0
        return img

    @pytest.mark.parametrize("overlap", [16, 20, -1])
    def test_invalid_overlap_raises(self, overlap):
        with pytest.raises(ValueError, match="overlap"):
            self._stub_model().segment_tiled(
                self._image(), tile_size=16, overlap=overlap, show_progress=False
            )

    def test_valid_overlap_finds_cell(self):
        result = self._stub_model().segment_tiled(
            self._image(), tile_size=32, overlap=8, show_progress=False
        )
        assert result.masks.max() >= 1


class TestMergeTiledMasks:
    """Tests for tiled mask merging."""

    def test_basic_merge(self):
        """Test basic tile merging."""
        from spatialgpu.segmentation.utils import merge_tiled_masks

        # Create two overlapping tiles
        tile1 = np.array(
            [
                [1, 1, 0],
                [1, 1, 0],
                [0, 0, 0],
            ]
        )

        tile2 = np.array(
            [
                [0, 0, 0],
                [0, 2, 2],
                [0, 2, 2],
            ]
        )

        tiles = [
            (tile1, (0, 0)),
            (tile2, (1, 1)),
        ]

        merged = merge_tiled_masks(tiles, output_shape=(4, 4), overlap=1)

        # Should have 2 distinct cells
        unique = np.unique(merged)
        assert len(unique) == 3  # 0 + 2 cells


class TestSyntheticImageGeneration:
    """Tests for synthetic image generation."""

    def test_generate_image(self):
        """Test synthetic image generation."""
        from spatialgpu.benchmarks.synthetic import generate_image_with_cells

        image, masks = generate_image_with_cells(
            n_cells=10,
            image_size=(128, 128),
            seed=42,
        )

        assert image.shape == (128, 128)
        assert masks.shape == (128, 128)
        assert image.dtype == np.float32
        assert masks.dtype == np.int32

        # Should have approximately n_cells
        n_cells = len(np.unique(masks)) - 1  # Exclude 0
        assert 5 <= n_cells <= 10  # Some cells may not fit


class TestTranscriptAssignment:
    """H13: off-image transcripts and non-contiguous cell IDs."""

    @staticmethod
    def _masks():
        m = np.zeros((10, 10), dtype=int)
        m[0:3, 0:3] = 5  # one cell, label 5 (non-contiguous, e.g. after filtering)
        m[6:10, 6:10] = 9
        return m

    def test_off_image_and_nan_transcripts_get_background(self):
        import pandas as pd

        from spatialgpu.segmentation.core import SegmentationResult
        from spatialgpu.segmentation.transcript import segment_transcripts

        tx = pd.DataFrame(
            {
                "x": [1.0, 50.0, -3.0, np.nan, 8.0],
                "y": [1.0, 1.0, 1.0, 1.0, 8.0],
            }
        )
        seg = SegmentationResult.from_masks(self._masks())
        out = segment_transcripts(tx, seg)
        # in cell 5, right of image, left of image, NaN, in cell 9
        assert list(out["cell_id"]) == [5, 0, 0, 0, 9]

    def test_density_with_non_contiguous_ids(self):
        import pandas as pd

        from spatialgpu.segmentation.transcript import transcript_density

        tx = pd.DataFrame({"x": [1.0, 2.0, 8.0], "y": [1.0, 1.0, 8.0]})
        density = transcript_density(tx, self._masks())
        assert density[5] == pytest.approx(2 / 9)
        assert density[9] == pytest.approx(1 / 16)


class TestSegmentCellsForwardsChannels:
    """M23: segment_cells(tile_size=...) must pass channels to the model."""

    @staticmethod
    def _recording_model():
        from scipy import ndimage

        from spatialgpu.segmentation.core import (
            BaseSegmentationModel,
            SegmentationResult,
        )

        class Recorder(BaseSegmentationModel):
            name = "recorder"
            seen = []

            def segment(self, image, diameter=None, **kwargs):
                Recorder.seen.append(kwargs.get("channels"))
                labels, _ = ndimage.label(
                    image[..., 0] > 0 if image.ndim == 3 else image > 0
                )
                return SegmentationResult.from_masks(labels, model_name=self.name)

        return Recorder(device="cpu")

    @pytest.mark.parametrize("tile_size", [None, 32])
    def test_channels_reach_model(self, tile_size):
        from spatialgpu.segmentation.core import segment_cells

        model = self._recording_model()
        type(model).seen = []
        image = np.zeros((64, 64, 2))
        image[20:30, 20:30, 0] = 1.0
        kw = (
            {}
            if tile_size is None
            else {"tile_size": tile_size, "overlap": 8, "show_progress": False}
        )
        segment_cells(image, model=model, channels=[1, 2], **kw)
        assert type(model).seen and all(c == [1, 2] for c in type(model).seen)


def _random_labels(shape=(80, 90), n_cells=40, seed=0):
    """Random touching cells, some on the image edge."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    seeds = np.zeros(shape, dtype=int)
    ys, xs = rng.integers(0, shape[0], n_cells), rng.integers(0, shape[1], n_cells)
    seeds[ys, xs] = np.arange(1, n_cells + 1)
    dist, (iy, ix) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    labels = seeds[iy, ix]
    labels[dist > 6] = 0  # background gaps between some cells
    return labels


def _boundaries_reference(masks, connectivity):
    """The original per-cell erosion loop."""
    from scipy import ndimage

    eroded = np.zeros_like(masks)
    struct = ndimage.generate_binary_structure(2, connectivity)
    for cid in np.unique(masks):
        if cid == 0:
            continue
        eroded[ndimage.binary_erosion(masks == cid, structure=struct)] = cid
    return (masks > 0) & (eroded != masks)


def _iou_reference(pred, gt, pred_ids, gt_ids):
    """The original pairwise full-image loop."""
    out = np.zeros((len(pred_ids), len(gt_ids)), dtype=np.float32)
    for i, p in enumerate(pred_ids):
        pm = pred == p
        for j, g in enumerate(gt_ids):
            gm = gt == g
            union = np.sum(pm | gm)
            if union > 0:
                out[i, j] = np.sum(pm & gm) / union
    return out


class TestVectorizedSegmentationKernels:
    """M18: vectorized boundaries / IoU equal the original per-cell loops."""

    @pytest.mark.parametrize("connectivity", [1, 2])
    @pytest.mark.parametrize("seed", [0, 1])
    def test_boundaries_identical(self, connectivity, seed):
        from spatialgpu.segmentation.utils import compute_boundaries

        m = _random_labels(seed=seed)
        np.testing.assert_array_equal(
            compute_boundaries(m, connectivity=connectivity),
            _boundaries_reference(m, connectivity),
        )

    @pytest.mark.parametrize("seed", [0, 1])
    def test_iou_matrix_identical(self, seed):
        from spatialgpu.segmentation.evaluation import _compute_iou_matrix_cpu

        gt = _random_labels(seed=seed)
        pred = np.roll(_random_labels(seed=seed + 10), 3, axis=1)
        pred_ids = np.unique(pred)[1:]
        gt_ids = np.unique(gt)[1:]
        np.testing.assert_array_equal(
            _compute_iou_matrix_cpu(pred, gt, pred_ids, gt_ids),
            _iou_reference(pred, gt, pred_ids, gt_ids),
        )


def _stub_cellpose(monkeypatch, version):
    """Fake cellpose.models with the API shape of a release (no torch needed).

    Shapes checked against the cellpose 3.1.1.3 and 4.2.1.1 wheels:
    v3 has models.Cellpose whose eval returns (masks, flows, styles, diams);
    v4 removed models.Cellpose (only CellposeModel, eval returns 3 values).
    """
    import sys
    import types

    masks = np.zeros((16, 16), dtype=np.int32)
    masks[2:6, 2:6] = 1
    masks[9:14, 8:12] = 2
    models = types.ModuleType("cellpose.models")

    class CellposeModel:
        def __init__(self, gpu=False, pretrained_model="cpsam", model_type=None):
            pass

        def eval(self, x, **kwargs):
            return masks, [None, None, None], None

    models.CellposeModel = CellposeModel
    if version == 3:

        class Cellpose:
            def __init__(self, gpu=False, model_type="cyto3", **kwargs):
                self.model_type = model_type

            def eval(self, x, channels=(0, 0), **kwargs):
                flows = [np.ones((16, 16, 3)), None, np.full((16, 16), 0.5)]
                return masks, flows, None, 12.0

        models.Cellpose = Cellpose
    pkg = types.ModuleType("cellpose")
    pkg.models = models
    monkeypatch.setitem(sys.modules, "cellpose", pkg)
    monkeypatch.setitem(sys.modules, "cellpose.models", models)


class TestCellposeApi:
    """H15: the wrapper works with the cellpose <4 API and refuses cellpose 4."""

    def test_v3_api(self, monkeypatch):
        from spatialgpu.segmentation.models import CellposeModel

        _stub_cellpose(monkeypatch, 3)
        result = CellposeModel(device="cpu").segment(np.zeros((16, 16)))
        assert result.n_cells == 2
        assert result.metadata["diameter"] == 12.0

    def test_v4_raises_clear_error(self, monkeypatch):
        from spatialgpu.segmentation.models import CellposeModel

        _stub_cellpose(monkeypatch, 4)
        with pytest.raises(ImportError, match="cellpose<4"):
            CellposeModel(device="cpu").segment(np.zeros((16, 16)))

    def test_pyproject_excludes_cellpose_4(self):
        from pathlib import Path

        packaging = pytest.importorskip("packaging.requirements")
        try:
            import tomllib
        except ImportError:  # Python 3.10
            tomllib = pytest.importorskip("tomli")

        repo = Path(__file__).resolve().parents[1]
        extras = tomllib.loads((repo / "pyproject.toml").read_text())["project"][
            "optional-dependencies"
        ]
        reqs = [
            packaging.Requirement(s)
            for extra in extras.values()
            for s in extra
            if s.startswith("cellpose")
        ]
        assert reqs
        for req in reqs:
            assert "3.1.1" in req.specifier
            assert "4.0" not in req.specifier, str(req)


@pytest.mark.parametrize("n_images, n_batches", [(8, 2), (9, 3), (4, 1)])
def test_segment_batch_progress_total(monkeypatch, n_images, n_batches):
    """L5: the progress total was len // batch_size + 1 (one too many if exact)."""
    import spatialgpu.segmentation.core as core

    totals = []

    def fake_tqdm(iterable, total=None, **kwargs):
        items = list(iterable)
        totals.append(len(items) if total is None else total)
        return items

    monkeypatch.setattr(core, "tqdm", fake_tqdm)
    segmenter = core.CellSegmenter(
        model=TestSegmentCellsForwardsChannels._recording_model()
    )
    images = [np.zeros((8, 8))] * n_images
    results = segmenter.segment_batch(images, batch_size=4)
    assert len(results) == n_images
    assert totals == [n_batches]


class TestCircularity:
    """D-M7: circularity uses a proper perimeter estimate (skimage regionprops),
    so values lie in [0, 1]; the pixel-count perimeter gave disks ~1.26."""

    @staticmethod
    def _masks():
        n = 200
        yy, xx = np.ogrid[:n, :n]
        masks = np.zeros((n, n), dtype=int)
        masks[(yy - 50) ** 2 + (xx - 50) ** 2 <= 20**2] = 3  # disk r=20
        masks[120:160, 120:160] = 7  # 40x40 square
        masks[20:30, 110:190] = 5  # 10x80 rectangle
        return masks

    def test_known_shapes(self):
        from spatialgpu.segmentation.utils import compute_circularity

        circ = compute_circularity(self._masks(), np.array([3, 7, 5]))
        disk, square, rect = circ
        assert 0.85 < disk <= 1.0
        assert abs(square - np.pi / 4) < 0.06
        assert rect < 0.4
        assert ((circ >= 0) & (circ <= 1)).all()

    def test_follows_cell_id_order_and_missing_ids(self):
        from spatialgpu.segmentation.utils import compute_circularity

        masks = self._masks()
        a = compute_circularity(masks, np.array([3, 7, 5]))
        b = compute_circularity(masks, np.array([5, 99, 3]))
        assert b[0] == a[2] and b[2] == a[0]
        assert b[1] == 0.0  # absent id
        np.testing.assert_array_equal(
            compute_circularity(masks), compute_circularity(masks, np.array([3, 5, 7]))
        )


def _stub_stardist(monkeypatch, seen):
    """Fake stardist.models.StarDist2D that records the image it gets."""
    import sys
    import types

    class StarDist2D:
        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def predict_instances(self, image, **kwargs):
            seen.append(np.array(image, copy=True))
            labels = np.zeros(image.shape[:2], dtype=np.int32)
            labels[1:4, 1:4] = 1
            return labels, {"prob": None}

    models = types.ModuleType("stardist.models")
    models.StarDist2D = StarDist2D
    pkg = types.ModuleType("stardist")
    pkg.models = models
    monkeypatch.setitem(sys.modules, "stardist", pkg)
    monkeypatch.setitem(sys.modules, "stardist.models", models)


class TestStarDistNormalisation:
    """D-M8: every input is percentile-normalised (csbdeep's 1-99.8 default),
    including float32 outside 0-1, which used to be passed through as is."""

    @staticmethod
    def _expected(x):
        x = x.astype(np.float32)
        lo, hi = np.percentile(x, 1), np.percentile(x, 99.8)
        return (x - lo) / (hi - lo + 1e-20)

    @pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.float64])
    def test_input_is_percentile_normalised(self, monkeypatch, dtype):
        from spatialgpu.segmentation.models import StarDistModel

        seen = []
        _stub_stardist(monkeypatch, seen)
        rng = np.random.default_rng(0)
        image = (rng.gamma(2.0, 300.0, (32, 32)) + 50).astype(dtype)
        StarDistModel(device="cpu").segment(image)
        assert seen[0].dtype == np.float32
        np.testing.assert_allclose(seen[0], self._expected(image), rtol=1e-5, atol=1e-6)

    def test_normalize_false_passes_image_through(self, monkeypatch):
        from spatialgpu.segmentation.models import StarDistModel

        seen = []
        _stub_stardist(monkeypatch, seen)
        image = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
        StarDistModel(device="cpu").segment(image, normalize=False)
        np.testing.assert_array_equal(seen[0], image)
