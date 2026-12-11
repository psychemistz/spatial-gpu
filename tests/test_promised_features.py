"""Explicit checks of the features promised in README.md and docs/reference.html.

- Quick Start pipeline runs on a 10x Visium folder and recovers known
  cell-type fractions (synthetic data with ground truth).
- Every function in docs/reference.html exists in the public API.
- No R dependency.
- Backend selection behaves as documented.
- GPU table: each listed function takes its GPU code path when CuPy is
  active, and GPU results agree with CPU.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scanpy")

sys.path.insert(0, str(Path(__file__).parent))
from _synthetic_visium import make_counts, make_truth, write_visium_dir  # noqa: E402

from tests._flashreg import require_flashregpy
from tests._gpu import gpu_available as _gpu_available  # noqa: F401
from tests._gpu import skipno_gpu

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def backend():
    """Set the backend for one test and always restore 'auto'."""
    import spatialgpu as sp

    yield sp.set_backend
    sp.set_backend("auto")


def _quickstart(path: Path):
    """The README Quick Start, verbatim apart from the data path."""
    import spatialgpu.deconvolution as spacet

    adata = spacet.create_spacet_object_10x(str(path))
    adata = spacet.quality_control(adata)
    adata = spacet.deconvolution(adata, cancer_type="BRCA")
    adata = spacet.cci_colocalization(adata)
    adata = spacet.cci_lr_network_score(adata)
    fig = spacet.visualize_spatial_feature(
        adata, spatial_type="CellFraction", spatial_features=["All"]
    )
    return adata, fig


@pytest.fixture(scope="module")
def truth():
    return make_truth()


@pytest.fixture(scope="module")
def visium_dir(truth, tmp_path_factory):
    return write_visium_dir(make_counts(truth), tmp_path_factory.mktemp("visium"))


@pytest.fixture(scope="module")
def quickstart_cpu(visium_dir):
    require_flashregpy()
    import spatialgpu as sp

    sp.set_backend("cpu")
    try:
        return _quickstart(visium_dir)
    finally:
        sp.set_backend("auto")


# ---------------------------------------------------------------------------
# Quick Start
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestQuickStart:
    def test_reads_all_spots(self, quickstart_cpu, truth):
        adata, _ = quickstart_cpu
        assert set(adata.obs_names) == set(truth.columns)
        assert {"UMI", "Gene"} <= set(adata.obs.columns)

    def test_fractions_valid(self, quickstart_cpu):
        prop = quickstart_cpu[0].uns["spacet"]["deconvolution"]["propMat"]
        assert np.isfinite(prop.values).all()
        assert (prop.values >= -1e-8).all()
        major = [
            "Malignant",
            *quickstart_cpu[0].uns["spacet"]["deconvolution"]["Ref"]["lineageTree"],
        ]
        assert (prop.loc[major].sum(axis=0) <= 1 + 1e-6).all()

    def test_fractions_recover_truth(self, quickstart_cpu, truth):
        prop = quickstart_cpu[0].uns["spacet"]["deconvolution"]["propMat"]
        for ct in truth.index:
            est = prop.loc[ct].reindex(truth.columns).values
            r = np.corrcoef(est, truth.loc[ct].values)[0, 1]
            assert r > 0.85, f"{ct}: r={r:.2f}"
            if ct != "Malignant":
                mae = np.abs(est - truth.loc[ct].values).mean()
                assert mae < 0.05, f"{ct}: MAE={mae:.3f}"

    def test_colocalization(self, quickstart_cpu):
        coloc = quickstart_cpu[0].uns["spacet"]["CCI"]["colocalization"]
        assert len(coloc) > 0
        assert coloc["fraction_rho"].between(-1, 1).all()
        assert coloc["fraction_pv"].between(0, 1).all()

    def test_lr_network_score(self, quickstart_cpu):
        adata = quickstart_cpu[0]
        cci = adata.uns["spacet"]["CCI"]
        score = cci["LRNetworkScore"]
        assert score.shape == (3, adata.n_obs)
        assert np.isfinite(score).all()
        pv = score[2]
        assert ((pv > 0) & (pv <= 1)).all()

    def test_visualization_figure(self, quickstart_cpu):
        import matplotlib.figure

        fig = quickstart_cpu[1]
        assert isinstance(fig, matplotlib.figure.Figure)
        n_types = quickstart_cpu[0].uns["spacet"]["deconvolution"]["propMat"].shape[0]
        assert sum(ax.has_data() for ax in fig.axes) >= n_types


# ---------------------------------------------------------------------------
# Documented API
# ---------------------------------------------------------------------------


def _documented_functions():
    html = (REPO / "docs" / "reference.html").read_text()
    names = set(re.findall(r"spacet\.([a-z_][a-z0-9_]+)\(", html))
    names |= set(re.findall(r"<code>([a-z_][a-z0-9_]+)\(", html))
    return sorted(names)


def test_reference_lists_functions():
    assert len(_documented_functions()) >= 30


@pytest.mark.parametrize("name", _documented_functions())
def test_documented_function_exists(name):
    import spatialgpu.deconvolution as spacet

    assert callable(getattr(spacet, name, None)), f"spacet.{name} missing"


def test_readme_gpu_table_functions_exist():
    import spatialgpu as sp
    import spatialgpu.deconvolution as spacet

    readme = (REPO / "README.md").read_text()
    table = re.findall(r"^\| `([a-z_]+)` \|", readme, flags=re.M)
    assert len(table) == 11
    for name in table:
        assert callable(getattr(spacet, name, None) or getattr(sp.graph, name, None))


# ---------------------------------------------------------------------------
# No R dependency
# ---------------------------------------------------------------------------


def test_no_r_dependency():
    code = (
        "import sys, spatialgpu, spatialgpu.deconvolution, spatialgpu.graph\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('rpy2', 'anndata2ri')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO)
    src = "\n".join(p.read_text() for p in (REPO / "spatialgpu").rglob("*.py"))
    assert "rpy2" not in src
    assert "Rscript" not in src


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


class TestBackendSelection:
    def test_cpu_forced(self, backend):
        import spatialgpu as sp

        backend("cpu")
        assert not sp.get_backend().is_gpu_active

    @pytest.mark.skipif(_gpu_available(), reason="needs a machine without GPU")
    def test_gpu_raises_when_unavailable(self, backend):
        with pytest.raises(RuntimeError):
            backend("gpu")

    @pytest.mark.skipif(_gpu_available(), reason="needs a machine without GPU")
    def test_auto_falls_back_to_cpu(self, backend):
        import spatialgpu as sp

        backend("auto")
        assert not sp.get_backend().is_gpu_active

    @skipno_gpu
    def test_auto_and_gpu_use_gpu(self, backend):
        import spatialgpu as sp

        backend("auto")
        assert sp.get_backend().is_gpu_active
        backend("gpu")
        assert sp.get_backend().is_gpu_active


# ---------------------------------------------------------------------------
# GPU table: every listed function reaches its GPU code path
# ---------------------------------------------------------------------------


class _Spy:
    def __init__(self, monkeypatch, module, name):
        self.calls = []
        orig = getattr(module, name)

        def wrapper(*args, **kwargs):
            self.calls.append(kwargs)
            return orig(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)


def _secact_adata(n_spots=1200, seed=0):
    import anndata as ad
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    genes = ["TGFB1", "IL6", "VEGFA", "CCL2", "CXCL12"] + [
        f"Gene{i}" for i in range(195)
    ]
    spots = [f"spot_{i}" for i in range(n_spots)]
    adata = ad.AnnData(
        X=csr_matrix(rng.poisson(5, (n_spots, len(genes))).astype(np.float64)),
        obs=pd.DataFrame(
            {
                "coordinate_x_um": rng.uniform(0, 3000, n_spots),
                "coordinate_y_um": rng.uniform(0, 3000, n_spots),
            },
            index=spots,
        ),
        var=pd.DataFrame(index=genes),
    )
    z = pd.DataFrame(rng.standard_normal((5, n_spots)), index=genes[:5], columns=spots)
    adata.uns["spacet"] = {
        "SecAct_output": {"SecretedProteinActivity": {"zscore": z, "pvalue": z.abs()}}
    }
    return adata


@pytest.fixture(scope="module")
def small_visium_dir(tmp_path_factory):
    truth = make_truth(n_rows=10, n_cols=10, seed=1)
    return write_visium_dir(
        make_counts(truth, seed=1), tmp_path_factory.mktemp("visium_small")
    )


@pytest.fixture(scope="module")
def deconvolved_small(small_visium_dir):
    """Small deconvolved object (CPU) used as input to downstream steps."""
    require_flashregpy()
    import spatialgpu as sp
    import spatialgpu.deconvolution as spacet

    sp.set_backend("cpu")
    try:
        adata = spacet.create_spacet_object_10x(str(small_visium_dir))
        adata = spacet.quality_control(adata)
        return spacet.deconvolution(adata, cancer_type="BRCA")
    finally:
        sp.set_backend("auto")


def _case_deconvolution(mp, small_visium_dir, deconvolved_small):
    import spatialgpu.core.gpu_ops as g
    import spatialgpu.deconvolution as spacet

    flashregpy = require_flashregpy()
    # Stage 1 (gpu_cormat) and Stage 2 (FlashReg's engine on its GPU backend)
    spies = [_Spy(mp, g, "gpu_cormat"), _Spy(mp, flashregpy, "spacet_deconv")]
    adata = spacet.quality_control(
        spacet.create_spacet_object_10x(str(small_visium_dir))
    )
    spacet.deconvolution(adata, cancer_type="BRCA")
    spies[1].calls = [c for c in spies[1].calls if c.get("backend") == "auto"]
    assert spies[0].calls and spies[1].calls
    return spies


def _case_cormat(mp, *_):
    import spatialgpu.core.gpu_ops as g
    from spatialgpu.deconvolution.core import cormat

    spy = _Spy(mp, g, "gpu_cormat")
    rng = np.random.default_rng(0)
    cormat(rng.normal(size=(100, 50)), rng.normal(size=(100, 1)))
    return [spy]


def _case_cci_colocalization(mp, _dir, deconvolved_small):
    import spatialgpu.core.gpu_ops as g
    import spatialgpu.deconvolution as spacet

    spy = _Spy(mp, g, "gpu_pairwise_spearmanr")
    spacet.cci_colocalization(deconvolved_small.copy())
    return [spy]


def _case_cci_lr_network_score(mp, _dir, deconvolved_small):
    import spatialgpu.core.gpu_ops as g
    import spatialgpu.deconvolution as spacet

    spy = _Spy(mp, g, "bipartite_edge_swap_batch")
    spacet.cci_lr_network_score(deconvolved_small.copy())
    return [spy]


def _case_distance_to_interface(mp, _dir, deconvolved_small):
    import spatialgpu.core.gpu_ops as g
    import spatialgpu.deconvolution as spacet

    spy = _Spy(mp, g, "gpu_cdist")
    adata = spacet.identify_interface(deconvolved_small.copy())
    # distance_to_interface only proceeds for a pair that cci_cell_type_pair
    # called interacting; provide that state directly (stroma spots labelled
    # Both / single type) so the test does not depend on the LR permutations.
    cci = adata.uns["spacet"]["CCI"]
    spots = adata.uns["spacet"]["deconvolution"]["propMat"].columns
    stroma = cci["interface"].loc["Interface", spots] == "Stroma"
    labels = np.array(["Both", "CAF", "Macrophage"])[np.arange(len(spots)) % 3]
    groups = pd.Series(np.where(stroma, labels, None), index=spots, dtype=object)
    cci["interaction"] = {
        "groupMat": pd.DataFrame(
            [groups.values], index=["CAF_Macrophage"], columns=spots
        ),
        "testRes": pd.DataFrame({"Interaction": [True]}, index=["CAF_Macrophage"]),
    }
    spacet.distance_to_interface(adata, ["CAF", "Macrophage"], n_permutation=50)
    assert "CAF_Macrophage" in cci["distance_to_interface"]
    return [spy]


def _case_gene_set_score(mp, _dir, deconvolved_small):
    import spatialgpu.core.gpu_ops as g
    import spatialgpu.deconvolution as spacet

    spy = _Spy(mp, g, "gpu_rankdata")
    genes = list(deconvolved_small.var_names[:20])
    spacet.gene_set_score(deconvolved_small.copy(), {"set": genes})
    return [spy]


def _case_secact_signaling_patterns(mp, *_):
    import spatialgpu.core.gpu_ops as g
    import spatialgpu.deconvolution as spacet

    spies = [_Spy(mp, g, "gpu_rankdata"), _Spy(mp, g, "gpu_cdist")]
    spacet.secact_signaling_patterns(_secact_adata(), k=2, seed=0)
    return spies


def _case_secact_signaling_velocity(mp, *_):
    import spatialgpu.deconvolution as spacet
    import spatialgpu.deconvolution.secact as secact

    spy = _Spy(mp, secact, "_build_weighted_matrix")
    spacet.secact_signaling_velocity(_secact_adata(), gene="TGFB1")
    spy.calls = [c for c in spy.calls if c.get("is_gpu")]
    return [spy]


def _case_cal_weights(mp, *_):
    import spatialgpu.core.gpu_ops as g
    import spatialgpu.deconvolution as spacet

    spy = _Spy(mp, g, "gpu_cdist")
    spacet.cal_weights(_secact_adata())
    return [spy]


def _case_spatial_neighbors(mp, *_):
    import spatialgpu as sp
    import spatialgpu.graph.neighbors as nb

    spy = _Spy(mp, nb, "_knn_graph_gpu")
    adata = _secact_adata()
    adata.obsm["spatial"] = adata.obs[["coordinate_x_um", "coordinate_y_um"]].values
    sp.graph.spatial_neighbors(adata, n_neighbors=6)
    return [spy]


def _case_nhood_enrichment(mp, *_):
    import spatialgpu as sp
    import spatialgpu.graph.analysis as an

    spy = _Spy(mp, an, "_nhood_enrichment_gpu")
    adata = _secact_adata()
    adata.obsm["spatial"] = adata.obs[["coordinate_x_um", "coordinate_y_um"]].values
    adata.obs["cluster"] = pd.Categorical(
        np.random.default_rng(0).choice(["A", "B", "C"], adata.n_obs)
    )
    sp.graph.spatial_neighbors(adata, n_neighbors=6)
    sp.graph.nhood_enrichment(adata, "cluster", n_perms=20, show_progress=False)
    return [spy]


GPU_TABLE = {
    "deconvolution": _case_deconvolution,
    "cormat": _case_cormat,
    "cci_colocalization": _case_cci_colocalization,
    "cci_lr_network_score": _case_cci_lr_network_score,
    "distance_to_interface": _case_distance_to_interface,
    "gene_set_score": _case_gene_set_score,
    "secact_signaling_patterns": _case_secact_signaling_patterns,
    "secact_signaling_velocity": _case_secact_signaling_velocity,
    "cal_weights": _case_cal_weights,
    "spatial_neighbors": _case_spatial_neighbors,
    "nhood_enrichment": _case_nhood_enrichment,
}


def test_gpu_table_cases_cover_readme():
    readme = (REPO / "README.md").read_text()
    table = re.findall(r"^\| `([a-z_]+)` \|", readme, flags=re.M)
    assert sorted(table) == sorted(GPU_TABLE)


@skipno_gpu
@pytest.mark.parametrize("name", sorted(GPU_TABLE))
def test_gpu_table_function_uses_gpu(
    name, backend, monkeypatch, small_visium_dir, deconvolved_small
):
    backend("gpu")
    spies = GPU_TABLE[name](monkeypatch, small_visium_dir, deconvolved_small)
    assert any(s.calls for s in spies), f"{name} never reached its GPU code path"


# ---------------------------------------------------------------------------
# GPU results agree with CPU on the Quick Start pipeline
# ---------------------------------------------------------------------------


@skipno_gpu
@pytest.mark.slow
class TestQuickStartGPUMatchesCPU:
    @pytest.fixture(scope="class")
    def quickstart_gpu(self, visium_dir):
        require_flashregpy()
        import spatialgpu as sp

        sp.set_backend("gpu")
        try:
            return _quickstart(visium_dir)
        finally:
            sp.set_backend("auto")

    def test_fractions_match(self, quickstart_cpu, quickstart_gpu):
        cpu = quickstart_cpu[0].uns["spacet"]["deconvolution"]["propMat"]
        gpu = quickstart_gpu[0].uns["spacet"]["deconvolution"]["propMat"]
        assert list(gpu.index) == list(cpu.index)
        gpu = gpu.reindex(columns=cpu.columns)
        assert np.abs(gpu.values - cpu.values).max() < 0.02

    def test_fractions_recover_truth(self, quickstart_gpu, truth):
        prop = quickstart_gpu[0].uns["spacet"]["deconvolution"]["propMat"]
        for ct in truth.index:
            est = prop.loc[ct].reindex(truth.columns).values
            r = np.corrcoef(est, truth.loc[ct].values)[0, 1]
            assert r > 0.85, f"{ct}: r={r:.2f}"

    def test_colocalization_match(self, quickstart_cpu, quickstart_gpu):
        key = ["cell_type_1", "cell_type_2"]
        cpu = quickstart_cpu[0].uns["spacet"]["CCI"]["colocalization"].set_index(key)
        gpu = quickstart_gpu[0].uns["spacet"]["CCI"]["colocalization"].set_index(key)
        gpu = gpu.reindex(cpu.index)
        np.testing.assert_allclose(gpu["fraction_rho"], cpu["fraction_rho"], atol=0.02)

    def test_lr_network_score_match(self, quickstart_cpu, quickstart_gpu):
        cpu = quickstart_cpu[0].uns["spacet"]["CCI"]["LRNetworkScore"]
        gpu = quickstart_gpu[0].uns["spacet"]["CCI"]["LRNetworkScore"]
        # Raw expression is deterministic; scores/p-values are permutation-based
        np.testing.assert_allclose(gpu[0], cpu[0], rtol=1e-5)
        assert np.corrcoef(gpu[1], cpu[1])[0, 1] > 0.9
