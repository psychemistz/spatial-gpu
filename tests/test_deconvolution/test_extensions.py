"""Tests for scRNA-seq reference generation (extensions module)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spatialgpu.deconvolution.extensions import generate_ref
from tests._flashreg import require_flashregpy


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


@pytest.fixture(scope="module")
def tumour_rich_deconvolved(tmp_path_factory):
    """Synthetic Visium (10x10) with 60 spots 85% malignant, deconvolved."""
    require_flashregpy()
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _synthetic_visium import make_counts, make_truth, write_visium_dir

    import spatialgpu.deconvolution as spacet

    truth = make_truth(n_rows=10, n_cols=10, seed=1)
    mal = np.where(np.arange(truth.shape[1]) < 60, 0.85, 0.05)
    truth.iloc[1:] = truth.iloc[1:].div(truth.iloc[1:].sum(), axis=1) * (1 - mal)
    truth.loc["Malignant"] = mal
    d = write_visium_dir(make_counts(truth, seed=1), tmp_path_factory.mktemp("v"))
    adata = spacet.quality_control(spacet.create_spacet_object_10x(str(d)))
    return spacet.deconvolution(adata, cancer_type="BRCA")


@pytest.fixture(scope="module")
def subclonal_deconvolved(tmp_path_factory):
    """As tumour_rich_deconvolved, with two tumour subclones (30 spots each)."""
    require_flashregpy()
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _synthetic_visium import (
        add_subclones,
        make_counts,
        make_truth,
        write_visium_dir,
    )

    import spatialgpu.deconvolution as spacet

    truth = make_truth(n_rows=10, n_cols=10, seed=1)
    mal = np.where(np.arange(truth.shape[1]) < 60, 0.85, 0.05)
    truth.iloc[1:] = truth.iloc[1:].div(truth.iloc[1:].sum(), axis=1) * (1 - mal)
    truth.loc["Malignant"] = mal
    tumour = list(truth.columns[:60])
    counts, second = add_subclones(make_counts(truth, seed=1), tumour)
    d = write_visium_dir(counts, tmp_path_factory.mktemp("v"))
    adata = spacet.quality_control(spacet.create_spacet_object_10x(str(d)))
    return spacet.deconvolution(adata, cancer_type="BRCA"), tumour, second


class TestMalignantStatesRecorded:
    """H2: malignant states are recorded so a second call is refused."""

    def test_states_recorded_in_lineage_tree(self, subclonal_deconvolved):
        import spatialgpu.deconvolution as spacet

        adata = spacet.deconvolution_malignant(subclonal_deconvolved[0].copy())
        deconv = adata.uns["spacet"]["deconvolution"]
        states = [
            i for i in deconv["propMat"].index if i.startswith("Malignant cell state")
        ]
        assert len(states) >= 2
        assert deconv["Ref"]["lineageTree"]["Malignant"] == states

    def test_states_recover_planted_subclones(self, subclonal_deconvolved):
        """D-M3: two planted subclones give two states, each dominant in its
        own spots."""
        import spatialgpu.deconvolution as spacet

        adata, tumour, second = subclonal_deconvolved
        prop = spacet.deconvolution_malignant(adata.copy()).uns["spacet"][
            "deconvolution"
        ]["propMat"]
        states = [i for i in prop.index if i.startswith("Malignant cell state")]
        assert states == ["Malignant cell state A", "Malignant cell state B"]
        first = [s for s in tumour if s not in second]
        a, b = prop.loc[states[0]], prop.loc[states[1]]
        # The first spot is in `second`, so cutree order names that subclone A
        assert a[second].mean() > 3 * a[first].mean()
        assert b[first].mean() > 3 * b[second].mean()

    def test_second_call_raises_instead_of_duplicating(self, subclonal_deconvolved):
        import spatialgpu.deconvolution as spacet

        adata = spacet.deconvolution_malignant(subclonal_deconvolved[0].copy())
        with pytest.raises(ValueError, match="multiple malignant cell states"):
            spacet.deconvolution_malignant(adata)
        assert (
            not adata.uns["spacet"]["deconvolution"]["propMat"].index.duplicated().any()
        )


def _malignant_sc(adata, n_per_state=30, seed=0):
    """Two malignant states drawn from the tumour-rich spots' mean profile."""
    from scipy import sparse

    rng = np.random.default_rng(seed)
    x = adata.X[:60]
    profile = np.asarray(x.mean(axis=0)).ravel()
    # Stable sort: many genes tie at the cut-off, and numpy versions order
    # ties differently under the default sort (CI picked other genes)
    keep = np.argsort(-profile, kind="stable")[:2000]
    genes = np.asarray(adata.var_names)[keep]
    profile = profile[keep] / profile[keep].sum()
    blocks = []
    for s in range(2):
        p = profile.copy()
        p[s * 50 : s * 50 + 50] *= 8
        blocks.append(rng.poisson(p / p.sum() * 5000, (n_per_state, len(p))).T)
    cells = [f"cell{i}" for i in range(2 * n_per_state)]
    counts = pd.DataFrame(np.hstack(blocks).astype(float), index=genes, columns=cells)
    ann = pd.DataFrame(
        {"cellID": cells, "cellType": np.repeat(["S1", "S2"], n_per_state)}
    )
    assert not sparse.issparse(counts.values)
    return counts, ann


def _custom_malignant(adata):
    import spatialgpu.deconvolution as spacet

    sc_counts, ann = _malignant_sc(adata)
    return spacet.deconvolution_malignant_custom_scrnaseq(
        adata.copy(),
        sc_counts=sc_counts,
        sc_annotation=ann,
        sc_lineage_tree={"Malignant": ["S1", "S2"]},
    )


class TestCustomScrnaseqMalignant:
    """M3: the custom-scRNA path, pinned before its helpers were shared.

    Re-recorded when solver="auto" became FlashReg's exact solver (see the
    golden's base_commit)."""

    GOLDEN = Path(__file__).resolve().parents[1] / "data" / "custom_malignant.npz"

    def test_output_unchanged(self, tumour_rich_deconvolved):
        adata = _custom_malignant(tumour_rich_deconvolved)
        deconv = adata.uns["spacet"]["deconvolution"]
        golden = np.load(self.GOLDEN)
        assert list(deconv["propMat"].index) == list(golden["rows"])
        # Solver output goes through BLAS; compare at rounding level
        np.testing.assert_allclose(
            deconv["propMat"].values, golden["propMat"], rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            adata.obsm["spacet_propMat"], golden["propMat"].T, rtol=0, atol=1e-9
        )
        assert list(deconv["malRef"]["refProfiles"].columns) == list(golden["ref_cols"])

    def test_states_recorded_and_second_call_raises(self, tumour_rich_deconvolved):
        import spatialgpu.deconvolution as spacet

        adata = _custom_malignant(tumour_rich_deconvolved)
        assert adata.uns["spacet"]["deconvolution"]["Ref"]["lineageTree"][
            "Malignant"
        ] == ["S1", "S2"]
        sc_counts, ann = _malignant_sc(adata)
        with pytest.raises(ValueError, match="multiple malignant cell states"):
            spacet.deconvolution_malignant_custom_scrnaseq(
                adata,
                sc_counts=sc_counts,
                sc_annotation=ann,
                sc_lineage_tree={"Malignant": ["S1", "S2"]},
            )


def _r_ward_d_partitions(dist, ks):
    """Naive R hclust(method="ward.D") on raw distances (Lance-Williams), cut
    at each k. Returns {k: list of frozensets of observation indices}."""
    n = len(dist)
    d = {(i, j): dist[i, j] for i in range(n) for j in range(i + 1, n)}
    members = {i: {i} for i in range(n)}
    out = {}
    while len(members) > 1:
        if len(members) in ks:
            out[len(members)] = [frozenset(m) for m in members.values()]
        (i, j), _ = min(d.items(), key=lambda kv: kv[1])
        ni, nj = len(members[i]), len(members[j])
        for k in members:
            if k in (i, j):
                continue
            nk = len(members[k])
            dki = d[tuple(sorted((k, i)))]
            dkj = d[tuple(sorted((k, j)))]
            d[tuple(sorted((k, i)))] = (
                (ni + nk) * dki + (nj + nk) * dkj - nk * d[(i, j)]
            ) / (ni + nj + nk)
        members[i] |= members.pop(j)
        d = {key: v for key, v in d.items() if j not in key}
    return out


def _clustering_counts(kind, seed):
    """genes x spots: "groups" = 3 planted groups; "noise" = no structure,
    per-spot gamma(0.5) gene noise (where ward.D vs ward.D2 and cutree vs
    fcluster numbering give different answers; seeds found by search)."""
    rng = np.random.default_rng(seed)
    n_genes, n_spots = 400, 45
    if kind == "groups":
        groups = np.repeat([0, 1, 2], 15)
        rng.shuffle(groups)
    base = rng.gamma(2.0, 2.0, n_genes)
    counts = np.empty((n_genes, n_spots))
    for s in range(n_spots):
        if kind == "groups":
            mu = base.copy()
            mu[groups[s] * 40 : groups[s] * 40 + 40] *= 6
        else:
            mu = base * rng.gamma(0.5, 2.0, n_genes)
        counts[:, s] = rng.poisson(mu)
    return counts


class TestMalignantClusteringMatchesR:
    """D-M3: states follow R's deconvolution.malignant clustering: MUDAN
    normalizeVariance + log10 + PCs, hclust ward.D on 1 - cor, k in 2:9 by
    the highest mean silhouette, states lettered in cutree (first-appearance)
    order."""

    @pytest.mark.parametrize(
        "kind, seed",
        [
            ("groups", 4),
            ("noise", 24),  # ward.D2 would give a different answer
            ("noise", 1),  # scipy's fcluster numbering would differ
        ],
    )
    def test_partition_k_and_letters(self, kind, seed):
        from sklearn.metrics import silhouette_score

        from spatialgpu.deconvolution import mudan
        from spatialgpu.deconvolution.extensions import _cluster_malignant_spots

        counts = _clustering_counts(kind, seed)
        n_genes, n_spots = counts.shape
        genes = np.array([f"g{i}" for i in range(n_genes)])
        spots = np.array([f"s{i}" for i in range(n_spots)])

        # Expected, from the R recipe with an independent ward.D
        norm, ods, _ = mudan._normalize_variance_python(
            mudan.sparse.csc_matrix(counts), 5, 0.05
        )
        assert len(ods) > 0
        logm = norm.copy()
        logm.data = np.log10(logm.data + 1)
        pcs = mudan._get_pcs(logm[ods, :], n_pcs=30)
        dist = np.maximum(1 - np.clip(np.corrcoef(pcs), -1, 1), 0)
        np.fill_diagonal(dist, 0)
        parts = _r_ward_d_partitions(dist, set(range(2, 10)))

        def labels_of(part):
            lab = np.empty(n_spots, dtype=int)
            # cutree numbering: clusters in order of their first observation
            for c, m in enumerate(sorted(part, key=min)):
                lab[list(m)] = c
            return lab

        sil = {
            k: silhouette_score(dist, labels_of(p), metric="precomputed")
            for k, p in parts.items()
        }
        k_best = max(range(2, 10), key=lambda k: (sil[k], -k))
        expected = np.array(list("ABCDEFGHI"))[labels_of(parts[k_best])]

        states, content = _cluster_malignant_spots(counts, genes, spots, None)
        assert states == sorted(set(expected))
        assert list(content.index) == list(spots)
        np.testing.assert_array_equal(content.values, expected)
        assert content.iloc[0] == "A"


def test_uniform_tumour_raises_clear_error(tumour_rich_deconvolved):
    """D-M3: one homogeneous tumour profile has no overdispersed genes; R's
    getPcs fails there too. Say so instead of a scipy distance error."""
    import spatialgpu.deconvolution as spacet

    with pytest.raises(ValueError, match="overdispersed"):
        spacet.deconvolution_malignant(tumour_rich_deconvolved.copy())
