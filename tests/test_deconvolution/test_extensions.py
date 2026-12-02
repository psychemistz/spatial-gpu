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


def test_de_fdr_adjusts_over_all_genes():
    """BH must use every tested gene (limma topTable), not just the top n."""
    from scipy import stats

    from spatialgpu.deconvolution.extensions import _de_ttest_python

    rng = np.random.default_rng(0)
    n_null, n_cells = 10000, 20
    noise = rng.normal(0, 0.2, (n_null + 1, 2 * n_cells))
    # Pick a shift giving raw p ~ 5e-6 for the first gene:
    # BH over 500 genes -> ~0.0025 (pass), over 10001 genes -> ~0.05 (fail).
    base1, base2 = noise[0, :n_cells], noise[0, n_cells:]
    shifts = np.linspace(0.2, 1.0, 2001)
    pvals = np.array(
        [stats.ttest_ind(base1 + s, base2, equal_var=False).pvalue for s in shifts]
    )
    shift = shifts[np.argmin(np.abs(np.log(pvals) - np.log(5e-6)))]
    noise[0, :n_cells] += shift
    assert shift > 0.25

    genes = np.array(["DE"] + [f"null{i}" for i in range(n_null)])
    g1 = np.r_[np.ones(n_cells, bool), np.zeros(n_cells, bool)]
    markers = _de_ttest_python(noise, genes, g1, ~g1, n_top=500)
    assert "DE" not in markers
