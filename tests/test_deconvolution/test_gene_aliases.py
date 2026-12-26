"""Older gene names in the data or the signature find their gene, as SecAct R's transferSymbol()."""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from spatialgpu.deconvolution.secact import (
    _expression_row,
    _prepare_expression,
    _rm_duplicates,
    _transfer_symbol,
)

GENES = ["IL8", "CXCL8", "TNF", "CSF2", "C1orf159", "NOT_A_GENE"]


def _adata(genes, as_sparse=False):
    X = np.array(
        [[1, 5, 2, 7, 3, 4], [2, 6, 1, 8, 3, 1], [0, 4, 9, 1, 2, 2]], dtype=float
    )
    return ad.AnnData(
        sparse.csr_matrix(X) if as_sparse else X,
        obs=pd.DataFrame(index=["s1", "s2", "s3"]),
        var=pd.DataFrame(index=genes),
    )


def test_old_names_are_mapped_and_case_is_kept():
    assert _transfer_symbol(["IL8", "TNFSF2", "C1orf159", "NOT_A_GENE"]) == [
        "CXCL8",
        "TNF",
        "C1orf159",
        "NOT_A_GENE",
    ]


def test_duplicates_keep_the_largest_row_first_on_a_tie_in_order():
    df = pd.DataFrame(
        {"s1": [5, 1, 5, 2, 9], "s2": [0, 1, 0, 2, 9]}, index=["B", "A", "B", "C", "A"]
    )
    df["row"] = range(5)
    df.loc[:, "s1"] -= df["row"]  # totals unchanged once "row" is counted
    kept = _rm_duplicates(df)
    assert kept["row"].tolist() == [0, 3, 4]


def test_the_larger_of_two_merged_rows_is_used():
    expr = _prepare_expression(_adata(GENES), 1e5)
    assert expr.index.tolist() == ["CXCL8", "TNF", "CSF2", "C1orf159", "NOT_A_GENE"]
    # s1: the CXCL8 row (5), not the IL8 row (1); total 21 after IL8 is dropped
    assert np.isclose(expr.loc["CXCL8", "s1"], np.log2(5 / 21 * 1e5 + 1))


def test_a_signature_with_an_older_name_finds_its_gene():
    expr = _prepare_expression(_adata(GENES), 1e5, ["GMCSF", "TNF", "Activin A"])
    assert "GMCSF" in expr.index and "CSF2" not in expr.index and "TNF" in expr.index
    both = _prepare_expression(_adata(GENES), 1e5, ["GMCSF", "CSF2"])
    assert "CSF2" in both.index and "GMCSF" not in both.index


def test_one_row_equals_the_full_matrix():
    for as_sparse in (False, True):
        a = _adata(GENES, as_sparse)
        # IL8 has its own row; GCP1 is an older name of CXCL8, whose larger row is used
        for name, source in [("IL8", 0), ("GCP1", 1), ("GMCSF", 3), ("TNF", 2)]:
            full = _prepare_expression(a, 1e5, [name])
            row = _expression_row(a, name, 1e5)
            np.testing.assert_array_equal(row.to_numpy(), full.loc[name].to_numpy())
            raw = np.asarray(_adata(GENES).X)[:, source]
            np.testing.assert_array_equal(_expression_row(a, name).to_numpy(), raw)
    assert _expression_row(_adata(GENES), "ABSENT", 1e5) is None


def test_a_name_the_data_has_is_used_as_it_is():
    """SecAct's table reads CIR1 as UBE2V1 and MPP6 as MPHOSPH6, other genes."""
    genes = ["UBE2V1", "CIR1", "TNF", "MPP6", "MPHOSPH6", "IFT70A"]
    a = _adata(genes)
    expr = _prepare_expression(a, 1e5, genes)
    assert expr.index.tolist() == genes
    want = np.log2(a.X / a.X.sum(axis=1, keepdims=True) * 1e5 + 1).T
    np.testing.assert_allclose(expr.to_numpy(), want, rtol=1e-14)
    for g in genes:
        full = _prepare_expression(a, 1e5, [g])
        row = _expression_row(a, g, 1e5)
        np.testing.assert_array_equal(row.to_numpy(), full.loc[g].to_numpy())
        raw = _expression_row(a, g).to_numpy()
        np.testing.assert_array_equal(raw, a.X[:, genes.index(g)])
    # CIR1 is the larger row, but UBE2V1 has its own
    only = _prepare_expression(a, 1e5, ["UBE2V1"])
    assert "CIR1" not in only.index
    assert (only.loc["UBE2V1"].rank() == expr.loc["UBE2V1"].rank()).all()
