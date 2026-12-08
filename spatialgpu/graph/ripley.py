"""
GPU-accelerated Ripley's spatial statistics.

Implements K, L, F, and G functions for spatial point pattern analysis.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
from tqdm import tqdm

if TYPE_CHECKING:
    import anndata as ad
    from numpy.typing import NDArray


def ripley(
    adata: ad.AnnData,
    cluster_key: str | None = None,
    mode: Literal["K", "L", "F", "G"] = "L",
    spatial_key: str = "spatial",
    radii: Sequence[float] | None = None,
    n_radii: int = 50,
    n_simulations: int = 100,
    seed: int | None = None,
    copy: bool = False,
    show_progress: bool = True,
) -> dict | None:
    """
    Compute Ripley's statistics with GPU acceleration.

    This is a drop-in replacement for `squidpy.gr.ripley`.

    Parameters
    ----------
    adata
        Annotated data object with spatial coordinates.
    cluster_key
        Key in `adata.obs` containing cluster labels. If None, analyzes all points.
    mode
        Ripley statistic to compute:
        - "K": Ripley's K function
        - "L": Ripley's L function (variance-stabilized K)
        - "F", "G": not implemented yet (raise NotImplementedError)
    spatial_key
        Key in `adata.obsm` containing spatial coordinates.
    radii
        Radii at which to compute statistics.
    n_radii
        Number of radii if not specified.
    n_simulations
        Number of simulations for confidence envelope.
    seed
        Random seed for reproducibility.
    copy
        Return results instead of storing in adata.
    show_progress
        Show progress bar.

    Returns
    -------
    If `copy=True`, returns dict with statistics.
    Otherwise stores in `adata.uns['ripley']`.

    Examples
    --------
    >>> import spatialgpu as sp
    >>> stats = sp.graph.ripley(adata, mode="L", copy=True)
    >>> stats["L"]  # L function values
    >>> stats["radii"]  # radii used
    """
    from spatialgpu.core.backend import get_backend
    from spatialgpu.graph.utils import get_cluster_codes, get_spatial_coords

    if mode in ("F", "G"):
        raise NotImplementedError(
            f"Ripley mode '{mode}' is not implemented; use 'K' or 'L'."
        )
    if mode not in ("K", "L"):
        raise ValueError(f"mode must be one of 'K', 'L'; got '{mode}'.")

    backend = get_backend()

    coords = get_spatial_coords(adata, spatial_key=spatial_key)

    # Compute bounding box
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    area = np.prod(maxs - mins)

    # Determine radii
    if radii is None:
        max_radius = np.min(maxs - mins) / 4
        radii = np.linspace(0, max_radius, n_radii)
    else:
        radii = np.array(radii)

    # Get cluster-specific analysis if requested
    if cluster_key is not None:
        categories, cluster_idx = get_cluster_codes(adata, cluster_key)

        results = {}
        too_small = []
        for cat_idx, cat in enumerate(categories):
            mask = cluster_idx == cat_idx
            cat_coords = coords[mask]
            if len(cat_coords) < 2:
                # K needs pairs: 0 points crash the bounding box, 1 point
                # divides by n(n-1) = 0. Report NaN for this category.
                too_small.append(cat)
                nan = np.full(len(radii), np.nan)
                results[cat] = {
                    "observed": nan,
                    "simulated_mean": nan.copy(),
                    "simulated_lo": nan.copy(),
                    "simulated_hi": nan.copy(),
                }
                continue
            cat_results = _compute_ripley(
                cat_coords,
                radii,
                mode,
                area,
                (mins, maxs),
                n_simulations,
                seed,
                backend.is_gpu_active,
                show_progress,
            )
            results[cat] = cat_results
        if too_small:
            warnings.warn(
                f"Ripley's statistic needs at least 2 cells per category; "
                f"categories with fewer than 2 get NaN: {too_small}",
                UserWarning,
                stacklevel=2,
            )
    else:
        results = _compute_ripley(
            coords,
            radii,
            mode,
            area,
            (mins, maxs),
            n_simulations,
            seed,
            backend.is_gpu_active,
            show_progress,
        )

    output = {
        "stats": results,
        "radii": radii,
        "mode": mode,
        "area": area,
    }

    if copy:
        return output

    adata.uns["ripley"] = output
    return None


def _compute_ripley(
    coords: NDArray,
    radii: NDArray,
    mode: str,
    area: float,
    window: tuple[NDArray, NDArray],
    n_simulations: int,
    seed: int | None,
    use_gpu: bool,
    show_progress: bool,
) -> dict:
    """Compute Ripley statistics for a set of coordinates.

    ``window`` (mins, maxs) is the tissue bounding box: ``area`` is its area
    and the null points are drawn in it, for every category (as squidpy draws
    them in its tissue window), not in the category's own bounding box.
    """
    if use_gpu:
        return _compute_ripley_gpu(
            coords, radii, mode, area, window, n_simulations, seed, show_progress
        )
    else:
        return _compute_ripley_cpu(
            coords, radii, mode, area, window, n_simulations, seed, show_progress
        )


def _compute_ripley_gpu(
    coords: NDArray,
    radii: NDArray,
    mode: str,
    area: float,
    window: tuple[NDArray, NDArray],
    n_simulations: int,
    seed: int | None,
    show_progress: bool,
) -> dict:
    """GPU implementation of Ripley statistics."""
    import cupy as cp

    from spatialgpu.core.array_utils import to_cpu, to_gpu

    # Local generator: a seed must not reset CuPy's process-wide stream
    rng = cp.random.RandomState(seed) if seed is not None else cp.random

    n_points = coords.shape[0]
    coords_gpu = to_gpu(coords.astype(np.float32))
    radii_gpu = to_gpu(radii.astype(np.float32))

    # Compute pairwise distances
    diff = coords_gpu[:, None, :] - coords_gpu[None, :, :]
    dists = cp.sqrt(cp.sum(diff**2, axis=2))

    # Compute K function
    K = to_cpu(_k_function(dists, radii_gpu, area, n_points, cp))

    # L function (the observed value when mode == "L")
    L = np.sqrt(K / np.pi) - radii

    # Simulation envelope
    sim_stats = []
    iterator = range(n_simulations)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Computing {mode} envelope")

    # Tissue window, in float32 like the coordinates on the GPU
    mins, maxs = (np.asarray(w, dtype=np.float32) for w in window)

    for _ in iterator:
        # Generate random points in bounding box
        rand_coords = rng.uniform(
            to_gpu(mins), to_gpu(maxs), size=(n_points, coords.shape[1])
        )

        # Compute K for random points
        rand_diff = rand_coords[:, None, :] - rand_coords[None, :, :]
        rand_dists = cp.sqrt(cp.sum(rand_diff**2, axis=2))

        K_sim = _k_function(rand_dists, radii_gpu, area, n_points, cp)

        if mode == "L":
            sim_stat = cp.sqrt(K_sim / np.pi) - radii_gpu
        else:
            sim_stat = K_sim

        sim_stats.append(to_cpu(sim_stat))

    sim_stats = np.array(sim_stats)

    result = {
        "observed": L if mode == "L" else K,
        "simulated_mean": np.mean(sim_stats, axis=0),
        "simulated_lo": np.percentile(sim_stats, 2.5, axis=0),
        "simulated_hi": np.percentile(sim_stats, 97.5, axis=0),
    }

    return result


def _k_function(dists, radii, area: float, n_points: int, xp):
    """Ripley's K at each radius from a pairwise distance matrix (np or cp)."""
    K = xp.zeros(len(radii), dtype=xp.float32)
    for i, r in enumerate(radii):
        # Count pairs within radius (excluding self)
        count = xp.sum((dists <= r) & (dists > 0))
        K[i] = (area / (n_points * (n_points - 1))) * count
    return K


def _compute_ripley_cpu(
    coords: NDArray,
    radii: NDArray,
    mode: str,
    area: float,
    window: tuple[NDArray, NDArray],
    n_simulations: int,
    seed: int | None,
    show_progress: bool,
) -> dict:
    """CPU implementation of Ripley statistics."""
    from scipy.spatial.distance import pdist, squareform

    # Local generator: a seed must not reset NumPy's process-wide stream
    rng = np.random.RandomState(seed) if seed is not None else np.random

    n_points = coords.shape[0]

    # Compute pairwise distances
    dists = squareform(pdist(coords))

    # Compute K function
    K = _k_function(dists, radii, area, n_points, np)

    # L function (the observed value when mode == "L")
    L = np.sqrt(K / np.pi) - radii

    # Simulation envelope
    sim_stats = []
    mins, maxs = window  # tissue window

    iterator = range(n_simulations)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Computing {mode} envelope")

    for _ in iterator:
        # Generate random points
        rand_coords = rng.uniform(mins, maxs, size=(n_points, coords.shape[1]))
        rand_dists = squareform(pdist(rand_coords))

        K_sim = _k_function(rand_dists, radii, area, n_points, np)

        if mode == "L":
            sim_stat = np.sqrt(K_sim / np.pi) - radii
        else:
            sim_stat = K_sim

        sim_stats.append(sim_stat)

    sim_stats = np.array(sim_stats)

    result = {
        "observed": L if mode == "L" else K,
        "simulated_mean": np.mean(sim_stats, axis=0),
        "simulated_lo": np.percentile(sim_stats, 2.5, axis=0),
        "simulated_hi": np.percentile(sim_stats, 97.5, axis=0),
    }

    return result
