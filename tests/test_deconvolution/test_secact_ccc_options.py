"""Statistical options of secact_spatial_ccc: fdr_scope, prefilter_split, null."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import KDTree

from spatialgpu.deconvolution.secact import secact_spatial_ccc


def contact_adata(seed: int = 0, n: int = 1500):
    """Uniform tissue, 3 types; SP0/SP1 activity driven by neighbor expression."""
    import anndata as ad

    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 600, (n, 2))
    ct = rng.choice(["A", "B", "C"], n)
    X = rng.poisson(2, (n, 60)).astype(float)
    sps = [f"SP{i}" for i in range(6)]
    X[:, :6] = rng.poisson(0.1, (n, 6))  # sparse baseline: low ratio off-source
    X[ct == "A", 0] += rng.poisson(20, (ct == "A").sum())
    X[ct == "B", 1] += rng.poisson(20, (ct == "B").sum())
    obs = pd.DataFrame(
        {"coordinate_x_um": xy[:, 0], "coordinate_y_um": xy[:, 1], "ct": ct},
        index=[f"c{i}" for i in range(n)],
    )
    adata = ad.AnnData(
        X=X, obs=obs, var=pd.DataFrame(index=sps + [f"G{i}" for i in range(54)])
    )
    z = rng.standard_normal((6, n))
    for i, js in enumerate(KDTree(xy).query_ball_point(xy, 30)):
        z[0, i] += 0.03 * X[js, 0].sum()
        z[1, i] += 0.03 * X[js, 1].sum()
    adata.uns["spacet"] = {
        "SecAct_output": {
            "SecretedProteinActivity": {
                "zscore": pd.DataFrame(z, index=sps, columns=obs.index)
            }
        }
    }
    return adata


def smooth_field(xy, rng, extent=1000.0, n_waves=6):
    """Stationary field, periodic on the [0, extent]^2 torus (wavelengths >= 250 um)."""
    f = np.zeros(len(xy))
    for _ in range(n_waves):
        k = np.zeros(2)
        while not k.any():
            k = rng.integers(-4, 5, 2)
        f += np.cos(xy @ (2 * np.pi * k / extent) + rng.uniform(0, 2 * np.pi))
    return f / np.sqrt(n_waves / 2)


def independent_fields_adata(n_sp: int = 40, n: int = 2000, seed: int = 1):
    """Expression and activity are independent smooth fields: no communication."""
    import anndata as ad

    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 1000, (n, 2))
    ct = rng.choice(["A", "B"], n)
    sps = [f"SP{i}" for i in range(n_sp)]
    X = np.vstack([rng.poisson(5 * np.exp(smooth_field(xy, rng))) for _ in sps]).T
    X = np.hstack([X, rng.poisson(50, (n, 20))]).astype(float)
    z = np.vstack([1.0 + smooth_field(xy, rng) for _ in sps])
    obs = pd.DataFrame(
        {"coordinate_x_um": xy[:, 0], "coordinate_y_um": xy[:, 1], "ct": ct},
        index=[f"c{i}" for i in range(n)],
    )
    adata = ad.AnnData(
        X=X, obs=obs, var=pd.DataFrame(index=sps + [f"G{i}" for i in range(20)])
    )
    keep_all = pd.DataFrame({"r": 1.0, "p": 0.0, "padj": 0.0}, index=sps)
    adata.uns["spacet"] = {
        "SecAct_output": {
            "SecretedProteinActivity": {
                "zscore": pd.DataFrame(z, index=sps, columns=obs.index)
            },
            "ccc_SP": keep_all,
        }
    }
    return adata


def run(adata, **kw):
    kw = {"radius": 30, "n_background": 200, **kw}
    secact_spatial_ccc(adata, "ct", **kw)
    return adata.uns["spacet"]["SecAct_output"]


def test_default_output_has_published_columns():
    out = run(contact_adata())
    ccc = out["SecretedProteinCCC"]
    assert list(ccc.columns) == [
        "sender",
        "secretedProtein",
        "receiver",
        "sender_count",
        "receiver_count",
        "neighboringCellPairs",
        "communicatingCellPairs",
        "ratio",
        "pv",
        "pv_adj",
    ]
    assert "SecretedProteinCCC_info" not in out
    assert {"SP0", "SP1"} <= set(ccc["secretedProtein"])


def test_fdr_all_tests_counts_every_test():
    out = run(contact_adata(), fdr_scope="all_tests", padj_cutoff=1.1)
    info = out["SecretedProteinCCC_info"]
    kept = out["ccc_SP"].query("r > 0.05 and padj < 0.01").index
    # 3 types -> 3 unordered pairs x 2 directions per kept protein
    assert info["n_tests"] == 6 * len(kept)
    assert info["ratio_filter"].startswith("post hoc")
    ccc = out["SecretedProteinCCC"]
    assert (ccc["ratio"] > 0.2).all()

    filtered = run(contact_adata(), padj_cutoff=1.1)["SecretedProteinCCC"]
    assert info["n_tests"] > len(filtered)
    key = ["sender", "secretedProtein", "receiver"]
    m = ccc.merge(filtered, on=key, suffixes=("_all", "_flt"))
    np.testing.assert_array_equal(m["pv_all"], m["pv_flt"])


def test_fdr_scope_validated():
    with pytest.raises(ValueError, match="fdr_scope"):
        run(contact_adata(n=200), fdr_scope="bogus")


def test_prefilter_split_selection_ignores_test_half():
    seed, n = 123, 1500
    a1 = contact_adata(n=n)
    out1 = run(a1, prefilter_split=True, seed=seed, padj_cutoff=0.05)
    sel = np.zeros(n, dtype=bool)
    sel[np.random.default_rng(seed).permutation(n)[: n // 2]] = True

    a2 = contact_adata(n=n)
    rng = np.random.default_rng(99)
    a2.X[~sel] = rng.poisson(3, a2.X[~sel].shape)
    z = a2.uns["spacet"]["SecAct_output"]["SecretedProteinActivity"]["zscore"]
    z.loc[:, ~sel] = rng.standard_normal((z.shape[0], (~sel).sum()))
    out2 = run(a2, prefilter_split=True, seed=seed, padj_cutoff=0.05)

    pd.testing.assert_frame_equal(out1["ccc_SP_split"], out2["ccc_SP_split"])
    assert "ccc_SP" not in out1
    ccc = out1["SecretedProteinCCC"]
    assert len(ccc) > 0
    ct = a1.obs["ct"].to_numpy()
    test_counts = {t: int(((ct == t) & ~sel).sum()) for t in "ABC"}
    assert all(ccc["sender_count"] == ccc["sender"].map(test_counts))


def test_toroidal_null_calibrated_on_independent_fields():
    """Independent autocorrelated fields: permutation null over-rejects."""
    adata = independent_fields_adata()
    kw = {"radius": 40, "ratio_cutoff": -1.0, "padj_cutoff": 1.1}
    perm = run(adata.copy(), **kw)["SecretedProteinCCC"]
    torus_out = run(adata.copy(), null="toroidal", **kw)
    torus = torus_out["SecretedProteinCCC"]
    assert len(perm) == len(torus) == 2 * 40
    assert (torus["n_null"] > 150).all()
    perm_rate = (perm["pv"] < 0.05).mean()
    torus_rate = (torus["pv"] < 0.05).mean()
    assert perm_rate > 0.3, perm_rate
    assert torus_rate < 0.15, torus_rate
    assert torus_out["SecretedProteinCCC_info"]["null"] == "toroidal"


def test_toroidal_null_detects_contact_signal():
    out = run(contact_adata(), null="toroidal", padj_cutoff=0.05)
    ccc = out["SecretedProteinCCC"]
    hits = ccc[ccc["secretedProtein"].isin(["SP0", "SP1"])]
    assert len(hits) > 0
    assert (hits["ccc"] > hits["null_mean"]).all()
    assert (ccc["pv"] <= 1.0).all()
