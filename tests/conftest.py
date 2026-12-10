"""Suite-wide test configuration."""

from __future__ import annotations

import os

import pytest

from tests._flashreg import require_flashregpy
from tests._gpu import GPU_AVAILABLE


def pytest_sessionstart(session):
    # On GPU nodes set SPATIALGPU_REQUIRE_GPU=1 so that a broken GPU stack
    # fails the run instead of silently skipping every GPU test.
    if os.environ.get("SPATIALGPU_REQUIRE_GPU") == "1" and not GPU_AVAILABLE:
        pytest.exit(
            "SPATIALGPU_REQUIRE_GPU=1 but no usable GPU (CuPy import, device or "
            "kernel launch failed; is `module load cuda` missing?)",
            returncode=1,
        )


@pytest.fixture(autouse=True)
def _restore_backend():
    """Tests that switch the global backend must not leak it to later tests."""
    yield
    import spatialgpu as sp

    sp.set_backend("auto")


@pytest.fixture
def flashregpy():
    """flashregpy (FlashReg's engine, which deconvolution needs); skips without it."""
    return require_flashregpy()
