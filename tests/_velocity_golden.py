"""Shared builders for the M7 velocity golden test (used to capture and to test)."""

import numpy as np
import pandas as pd

ARROW_COLS = ["x_start", "y_start", "x_change", "y_change", "x_end", "y_end", "vec_len"]


def velocity_adata(n_spots=150, seed=11):
    """Sparse counts with duplicate gene names, partial activity coverage."""
    import anndata as ad
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    genes = ["TGFB1", "IL6", "TGFB1", "Gene3", "Gene3"] + [
        f"Gene{i}" for i in range(5, 60)
    ]
    counts = rng.poisson(3, (n_spots, len(genes))).astype(np.float64)
    counts[:, 2] += rng.poisson(2, n_spots)  # second TGFB1 row has the larger total
    counts[:, 4] += 1  # second Gene3 row dropped or kept changes TPM column sums
    counts[rng.random(counts.shape) < 0.3] = 0
    spots = [f"s{i}" for i in range(n_spots)]
    adata = ad.AnnData(
        X=csr_matrix(counts),
        obs=pd.DataFrame(
            {
                "coordinate_x_um": rng.uniform(0, 1000, n_spots),
                "coordinate_y_um": rng.uniform(0, 1000, n_spots),
                "cell_type": rng.choice(["A", "B"], n_spots),
            },
            index=spots,
        ),
        var=pd.DataFrame(index=genes),
    )
    covered = spots[3:]  # activity does not cover every spot
    sp_names = ["TGFB1", "IL6"]
    zscore = pd.DataFrame(
        rng.standard_normal((2, len(covered))), index=sp_names, columns=covered
    )
    adata.uns["spacet"] = {
        "SecAct_output": {
            "SecretedProteinActivity": {"zscore": zscore, "pvalue": zscore * 0}
        }
    }
    return adata


def compute():
    """Velocity outputs as a flat dict of arrays."""
    import spatialgpu as sp
    from spatialgpu.deconvolution.secact import (
        secact_signaling_velocity,
        secact_signaling_velocity_scst,
    )

    sp.set_backend("cpu")
    out = {}
    for gene in ("TGFB1", "IL6"):
        for mode in ("sending", "receiving"):
            r = secact_signaling_velocity(
                velocity_adata(), gene=gene, signal_mode=mode, radius=150, sigma=80
            )
            out[f"{gene}_{mode}_arrows"] = r["arrows"][ARROW_COLS].to_numpy(float)
            out[f"{gene}_{mode}_points"] = r["points"].to_numpy(float)
    r = secact_signaling_velocity_scst(
        velocity_adata(), "A", "TGFB1", "B", "cell_type", radius=120
    )
    out["scst_arrows"] = r["arrows"].to_numpy(float)
    return out
