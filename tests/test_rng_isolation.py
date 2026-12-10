"""M13: seeded functions use a local RNG, leaving NumPy's global stream alone.

Seeded outputs must stay bit-identical to values recorded from the code
before the change (tests/data/rng_golden.npz, see its base_commit).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scanpy")

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from _rng_golden import compute, malignant_states  # noqa: E402

GOLDEN = np.load(Path(__file__).parent / "data" / "rng_golden.npz")


def _global_state_untouched(fn):
    np.random.seed(12345)
    expected_next = np.random.random(3)
    np.random.seed(12345)
    fn()
    return np.array_equal(np.random.random(3), expected_next)


def test_seeded_functions_leave_global_rng_alone():
    assert _global_state_untouched(compute)


@pytest.mark.slow
@pytest.mark.usefixtures("flashregpy")
def test_malignant_clustering_leaves_global_rng_alone():
    assert _global_state_untouched(malignant_states)


def test_seeded_outputs_unchanged():
    got = compute()
    np.testing.assert_array_equal(got["nhood_z"], GOLDEN["nhood_z"])
    np.testing.assert_array_equal(got["ripley_sim_mean"], GOLDEN["ripley_sim_mean"])
    np.testing.assert_array_equal(got["subsample_idx"], GOLDEN["subsample_idx"])
    np.testing.assert_array_equal(got["downsample_ids"], GOLDEN["downsample_ids"])


@pytest.mark.slow
@pytest.mark.usefixtures("flashregpy")
def test_malignant_states_unchanged():
    # The clustering/solvers go through BLAS, whose rounding differs between
    # CPU models (max ~5e-12 seen on a GPU node vs the login node). The RNG
    # change must not alter the result, so compare at rounding level; the
    # RNG-only outputs above stay bit-identical. This array was re-recorded
    # for D-M3 (R's MUDAN clustering, two-subclone data): see
    # GOLDEN["malignant_states_commit"]; the others are from base_commit. It
    # was re-recorded again when solver="auto" became FlashReg's exact solver.
    np.testing.assert_allclose(
        malignant_states(), GOLDEN["malignant_states"], rtol=0, atol=1e-9
    )


SYNTHETIC_GOLDEN = Path(__file__).parent / "data" / "synthetic_golden.npz"


def test_synthetic_generators_leave_global_rng_alone():
    from _rng_golden import synthetic

    assert _global_state_untouched(synthetic)


def test_synthetic_outputs_unchanged():
    from _rng_golden import synthetic

    golden = np.load(SYNTHETIC_GOLDEN)
    got = synthetic()
    assert sorted(got) == sorted(k for k in golden.files if k != "base_commit")
    for key, val in got.items():
        np.testing.assert_array_equal(val, golden[key], err_msg=key)
