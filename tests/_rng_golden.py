"""Shared builders for the M13 RNG golden test (used to capture and to test)."""

import numpy as np
import pandas as pd


def graph_adata():
    import anndata as ad

    rng = np.random.default_rng(7)
    n = 200
    a = ad.AnnData(
        X=np.zeros((n, 1)), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)])
    )
    a.obs["cluster"] = pd.Categorical(rng.choice(["A", "B", "C"], n))
    a.obsm["spatial"] = rng.uniform(0, 100, (n, 2))
    return a


def sc_inputs():
    rng = np.random.default_rng(3)
    cells = [f"cell{i}" for i in range(60)]
    ann = pd.DataFrame(
        {"cellID": cells, "cellType": rng.choice(["T", "B", "M"], 60)}, index=cells
    )
    counts = pd.DataFrame(
        rng.poisson(2, (10, 60)), index=[f"g{i}" for i in range(10)], columns=cells
    )
    return counts, ann


def compute():
    import spatialgpu as sp
    from spatialgpu.deconvolution.extensions import _downsample_cells
    from spatialgpu.graph.utils import subsample_graph

    sp.set_backend("cpu")
    a = graph_adata()
    # symmetric=True: the graph these values were recorded on (N5 made the
    # directed graph the default)
    sp.graph.spatial_neighbors(a, n_neighbors=6, symmetric=True)
    z, _ = sp.graph.nhood_enrichment(
        a, "cluster", n_perms=20, seed=0, copy=True, show_progress=False
    )
    rip = sp.graph.ripley(
        a,
        cluster_key=None,
        mode="L",
        n_simulations=5,
        n_radii=8,
        seed=0,
        copy=True,
        show_progress=False,
    )
    _, idx = subsample_graph(a.obsp["spatial_connectivities"], n_samples=50, seed=0)
    counts, ann = sc_inputs()
    _, ann_ds = _downsample_cells(counts, ann, n_cell_each_lineage=8)
    return {
        "nhood_z": np.asarray(z, dtype=float),
        "ripley_sim_mean": np.asarray(rip["stats"]["simulated_mean"], dtype=float),
        "subsample_idx": np.asarray(idx),
        "downsample_ids": np.asarray(ann_ds["cellID"].astype(str).values, dtype=str),
    }


def malignant_states():
    """deconvolution_malignant state fractions on two-subclone synthetic data."""
    import tempfile
    from pathlib import Path

    from _synthetic_visium import (
        add_subclones,
        make_counts,
        make_truth,
        write_visium_dir,
    )

    import spatialgpu as sp
    import spatialgpu.deconvolution as spacet

    sp.set_backend("cpu")
    truth = make_truth(n_rows=10, n_cols=10, seed=1)
    mal = np.where(np.arange(truth.shape[1]) < 60, 0.85, 0.05)
    truth.iloc[1:] = truth.iloc[1:].div(truth.iloc[1:].sum(), axis=1) * (1 - mal)
    truth.loc["Malignant"] = mal
    # Two subclones: a uniform tumour has no states (D-M3; R fails there too)
    counts, _ = add_subclones(make_counts(truth, seed=1), list(truth.columns[:60]))
    d = write_visium_dir(counts, Path(tempfile.mkdtemp()) / "v")
    adata = spacet.quality_control(spacet.create_spacet_object_10x(str(d)))
    adata = spacet.deconvolution_malignant(
        spacet.deconvolution(adata, cancer_type="BRCA")
    )
    prop = adata.uns["spacet"]["deconvolution"]["propMat"]
    states = prop.loc[[i for i in prop.index if i.startswith("Malignant cell state")]]
    return states.sort_index(axis=1).to_numpy(dtype=float)


def synthetic():
    """N3: seeded benchmark generators (small sizes)."""
    from spatialgpu.benchmarks.synthetic import (
        generate_image_with_cells,
        generate_spatial_clusters,
        generate_synthetic_data,
    )

    a = generate_synthetic_data(n_cells=50, n_genes=20, n_clusters=3, seed=5)
    b = generate_spatial_clusters(
        n_cells_per_cluster=20, n_clusters=3, n_genes=30, seed=6
    )
    image, masks = generate_image_with_cells(n_cells=5, image_size=(64, 64), seed=7)
    return {
        "syn_X": a.X.toarray(),
        "syn_spatial": a.obsm["spatial"],
        "syn_cluster": np.asarray(a.obs["cluster"], dtype=str),
        "clu_X": b.X.toarray(),
        "clu_spatial": b.obsm["spatial"],
        "img_image": image,
        "img_masks": masks,
    }
