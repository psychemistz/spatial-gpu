"""Tests for scRNA-seq reference generation (extensions module)."""

import numpy as np
import pandas as pd

from spatialgpu.deconvolution.extensions import generate_ref


def _sc_data(n_per_type=30, n_genes=60, seed=0):
    rng = np.random.default_rng(seed)
    types = ["A", "B", "C"]
    cell_ids = [f"c{i}" for i in range(n_per_type * len(types))]
    labels = np.repeat(types, n_per_type)
    counts = rng.poisson(2, (n_genes, len(cell_ids))).astype(float)
    for t_idx in range(len(types)):
        cols = labels == types[t_idx]
        counts[t_idx * 10 : t_idx * 10 + 10, cols] += rng.poisson(40, (10, cols.sum()))
    sc_counts = pd.DataFrame(
        counts, index=[f"g{i}" for i in range(n_genes)], columns=cell_ids
    )
    ann = pd.DataFrame({"cellID": cell_ids, "cellType": labels})
    return sc_counts, ann


def test_generate_ref_independent_of_annotation_row_order():
    sc_counts, ann = _sc_data()
    tree = {"A": ["A"], "B": ["B"], "C": ["C"]}
    ref = generate_ref(sc_counts, ann, tree)
    shuffled = ann.sample(frac=1, random_state=1).reset_index(drop=True)
    ref_shuffled = generate_ref(sc_counts, shuffled, tree)

    pd.testing.assert_frame_equal(
        ref["refProfiles"].sort_index(axis=1),
        ref_shuffled["refProfiles"].sort_index(axis=1),
    )
    assert {k: sorted(v) for k, v in ref["sigGenes"].items()} == {
        k: sorted(v) for k, v in ref_shuffled["sigGenes"].items()
    }
    # Marker block for A is g0..g9
    assert set(ref["sigGenes"]["A"]) & {f"g{i}" for i in range(10)}
