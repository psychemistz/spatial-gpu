"""Tests for the test-suite infrastructure (tests/conftest.py)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._gpu import GPU_AVAILABLE

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(GPU_AVAILABLE, reason="needs a machine without a usable GPU")
def test_require_gpu_fails_without_gpu():
    """M24: SPATIALGPU_REQUIRE_GPU=1 turns 'no GPU' into a failed run."""
    env = {**os.environ, "SPATIALGPU_REQUIRE_GPU": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_infra.py::test_trivial",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "SPATIALGPU_REQUIRE_GPU=1 but no usable GPU" in proc.stdout + proc.stderr


def test_trivial():
    assert True


def test_backend_restored_between_tests_part1():
    """M25: a test may switch the backend; the autouse fixture resets it."""
    import spatialgpu as sp

    sp.set_backend("cpu")
    assert not sp.get_backend().is_gpu_active


def test_backend_restored_between_tests_part2():
    import spatialgpu as sp

    expected = GPU_AVAILABLE  # "auto" -> GPU iff usable
    assert sp.get_backend().is_gpu_active == expected


# Import name -> acceptable distribution names (first match is enough)
_DIST_FOR_IMPORT = {
    "sklearn": ["scikit-learn"],
    "cupy": ["cupy-cuda12x", "cupy-cuda11x"],
    "cupyx": ["cupy-cuda12x", "cupy-cuda11x"],
    "cuml": ["cuml-cu12", "cuml-cu11"],
    "cugraph": ["cugraph-cu12", "cugraph-cu11"],
}


def test_every_third_party_import_is_declared():
    """M28: each package imported by spatialgpu is a declared (optional) dependency."""
    import ast
    import re

    try:
        import tomllib  # Python 3.11+
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")

    meta = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    declared = set()
    for spec in meta["dependencies"] + [
        s for extra in meta["optional-dependencies"].values() for s in extra
    ]:
        name = re.split(r"[<>=!~\[; ]", spec, maxsplit=1)[0].strip().lower()
        declared.add(name)

    imported = set()
    for f in (REPO / "spatialgpu").rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported.add(node.module.split(".")[0])
    third_party = {
        m for m in imported if m not in sys.stdlib_module_names and m != "spatialgpu"
    }

    missing = sorted(
        m
        for m in third_party
        if not any(d in declared for d in _DIST_FOR_IMPORT.get(m, [m.lower()]))
    )
    assert not missing, f"imported but not declared in pyproject.toml: {missing}"
