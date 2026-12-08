"""D-M9: parameters that are accepted but ignored warn when a non-default
value is passed (DeprecationWarning), and stay silent at their defaults."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("scanpy")


def _call(func, *args, **kwargs):
    # The warning is raised before any work; the call may then fail on the
    # placeholder inputs, which is irrelevant here.
    try:
        func(*args, **kwargs)
    except Exception:
        pass


def _cases():
    import spatialgpu.deconvolution.extensions as ext
    import spatialgpu.deconvolution.interaction as inter
    import spatialgpu.deconvolution.secact as secact
    import spatialgpu.graph.neighbors as nb
    import spatialgpu.graph.utils as gu
    import spatialgpu.io.readers as readers
    import spatialgpu.segmentation.transcript as tx
    import spatialgpu.visualization.segmentation as vseg

    return [
        (ext.generate_ref, (None, None, None), {"n_jobs": 4}, "n_jobs"),
        (inter.cci_lr_network_score, (None,), {"n_jobs": 4}, "n_jobs"),
        (secact.secact_spatial_ccc, (None, "ct"), {"n_jobs": 4}, "n_jobs"),
        (
            secact.secact_signaling_velocity_scst,
            (None, "a", "p", "b", "ct"),
            {"scale_factor": 10.0},
            "scale_factor",
        ),
        (
            nb.knn_graph,
            (np.zeros((3, 2)),),
            {"return_distance": False},
            "return_distance",
        ),
        (gu.get_spatial_coords, (None,), {"library_id": "lib"}, "library_id"),
        (readers.read_merscope, ("/nonexistent",), {"region": "r0"}, "region"),
        (readers.read_spatial_csv, ("/nonexistent",), {"gene_col": "g"}, "gene_col"),
        (readers.read_spatial_csv, ("/nonexistent",), {"cell_col": "c"}, "cell_col"),
        (tx.segment_transcripts, (None, None), {"gene_col": "g"}, "gene_col"),
        (tx.assign_transcripts_to_cells, (object(), None, None), {}, "adata"),
        (vseg.show_boundaries, (None, None), {"linewidth": 2.0}, "linewidth"),
    ]


@pytest.mark.parametrize("i", range(12))
def test_non_default_value_warns(i):
    func, args, kwargs, param = _cases()[i]
    with pytest.warns(DeprecationWarning, match=f"'{param}' is ignored"):
        _call(func, *args, **kwargs)


def test_defaults_do_not_warn():
    import spatialgpu.graph.neighbors as nb
    import spatialgpu.segmentation.transcript as tx

    # Record (not raise): _call swallows exceptions, which would hide them
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        nb.knn_graph(np.random.default_rng(0).uniform(0, 1, (10, 2)), n_neighbors=3)
        _call(tx.assign_transcripts_to_cells, None, None, None)
    assert not [w for w in record if "is ignored" in str(w.message)]
