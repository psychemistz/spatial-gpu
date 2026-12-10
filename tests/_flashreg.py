"""Shared flashregpy detection for the test suite.

Deconvolution runs on FlashReg's engine (flashregpy), the optional extra
``spatial-gpu[flashreg]``. FlashRegPy is private until FlashReg is released,
so CI cannot install it: tests that need it skip with this reason.
"""

from __future__ import annotations

import pytest

FLASHREGPY_REASON = (
    'needs flashregpy (pip install "spatial-gpu[flashreg]"); FlashRegPy is '
    "private until FlashReg is released, so CI skips this"
)


def require_flashregpy():
    """flashregpy, or skip the calling test (or fixture) with the reason."""
    return pytest.importorskip("flashregpy", reason=FLASHREGPY_REASON)
