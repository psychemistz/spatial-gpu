"""Tests for MUDAN clustering helpers."""

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster

from spatialgpu.deconvolution.mudan import _ward_d_linkage


def _naive_ward_d(dist):
    """Reference R hclust(method="ward.D"): Lance-Williams on unsquared D.

    Returns merge heights and the partition after each merge.
    """
    n = dist.shape[0]
    d = dist.astype(float).copy()
    np.fill_diagonal(d, np.inf)
    sizes = dict.fromkeys(range(n), 1)
    members = {i: {i} for i in range(n)}
    active = list(range(n))
    heights, partitions = [], []
    for _ in range(n - 1):
        sub = d[np.ix_(active, active)]
        a, b = np.unravel_index(np.argmin(sub), sub.shape)
        i, j = active[a], active[b]
        h = d[i, j]
        ni, nj = sizes[i], sizes[j]
        for k in active:
            if k in (i, j):
                continue
            nk = sizes[k]
            new = ((ni + nk) * d[k, i] + (nj + nk) * d[k, j] - nk * h) / (ni + nj + nk)
            d[i, k] = d[k, i] = new
        sizes[i] = ni + nj
        members[i] |= members.pop(j)
        active.remove(j)
        heights.append(h)
        partitions.append({frozenset(m) for m in members.values()})
    return np.array(heights), partitions


def _correlation_distance(n_spots, seed):
    rng = np.random.default_rng(seed)
    pcs = rng.normal(size=(n_spots, 10))
    dist = np.maximum(1 - np.clip(np.corrcoef(pcs), -1, 1), 0)
    np.fill_diagonal(dist, 0)
    return dist


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ward_d_heights_match_r(seed):
    dist = _correlation_distance(40, seed)
    ref_heights, _ = _naive_ward_d(dist)
    Z = _ward_d_linkage(dist)
    np.testing.assert_allclose(np.sort(Z[:, 2]), np.sort(ref_heights), rtol=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ward_d_cuts_match_r(seed):
    n = 40
    dist = _correlation_distance(n, seed)
    _, ref_partitions = _naive_ward_d(dist)
    Z = _ward_d_linkage(dist)
    for k in range(2, 10):
        labels = fcluster(Z, t=k, criterion="maxclust")
        got = {frozenset(np.flatnonzero(labels == c)) for c in np.unique(labels)}
        assert got == ref_partitions[n - k - 1], f"k={k}"
