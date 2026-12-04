"""Shared GPU detection for the test suite."""

from __future__ import annotations

import pytest


def gpu_available() -> bool:
    """True if CuPy imports, sees a device and can run a kernel.

    Running a kernel also catches missing CUDA runtime libraries (e.g.
    libnvrtc without `module load cuda`), which import + device count miss.
    """
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return False
        return int(cp.arange(3).sum().item()) == 3
    except Exception:
        return False


GPU_AVAILABLE = gpu_available()
skipno_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="No GPU available")
