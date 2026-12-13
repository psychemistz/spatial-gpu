"""
Utility functions for segmentation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from numpy.typing import NDArray


def compute_centroids(
    masks: NDArray,
    cell_ids: NDArray | None = None,
) -> NDArray:
    """
    Compute cell centroids from mask array.

    Parameters
    ----------
    masks
        Integer mask array.
    cell_ids
        Cell IDs to compute centroids for.

    Returns
    -------
    array
        Centroids, shape (n_cells, 2) as (y, x).
    """
    if cell_ids is None:
        cell_ids = np.unique(masks)
        cell_ids = cell_ids[cell_ids != 0]

    centroids = ndimage.center_of_mass(
        masks > 0,
        labels=masks,
        index=cell_ids,
    )

    return np.array(centroids)


def compute_areas(
    masks: NDArray,
    cell_ids: NDArray | None = None,
) -> NDArray:
    """
    Compute cell areas from mask array.

    Parameters
    ----------
    masks
        Integer mask array.
    cell_ids
        Cell IDs to compute areas for.

    Returns
    -------
    array
        Areas in pixels.
    """
    if cell_ids is None:
        cell_ids = np.unique(masks)
        cell_ids = cell_ids[cell_ids != 0]

    areas = ndimage.sum(
        np.ones_like(masks),
        labels=masks,
        index=cell_ids,
    )

    return np.array(areas)


def compute_boundaries(
    masks: NDArray,
    connectivity: int = 1,
) -> NDArray:
    """
    Compute cell boundaries from mask array.

    Parameters
    ----------
    masks
        Integer mask array.
    connectivity
        Connectivity for boundary detection.

    Returns
    -------
    array
        Boolean boundary mask.
    """
    # A labelled pixel is a boundary iff some neighbour (within the
    # structuring element, image edge counting as background) has another
    # label -- exactly what the per-cell binary_erosion loop computed, but in
    # one pass instead of one full-image erosion per cell.
    struct = ndimage.generate_binary_structure(2, 1 if connectivity == 1 else 2)
    nbr_max = ndimage.maximum_filter(masks, footprint=struct, mode="constant", cval=0)
    nbr_min = ndimage.minimum_filter(masks, footprint=struct, mode="constant", cval=0)
    boundaries = (masks > 0) & ((nbr_max != masks) | (nbr_min != masks))

    return boundaries


def compute_circularity(
    masks: NDArray,
    cell_ids: NDArray | None = None,
) -> NDArray:
    """
    Compute cell circularity (4 * pi * area / perimeter^2).

    The perimeter is skimage's ``regionprops`` estimate (4-connectivity
    contour length), not a count of boundary pixels: counting pixels
    undercounts diagonal edges and gave disks values near 1.26. A digital
    disk now scores just under 1 (about 0.91 at radius 20) and a square
    about pi/4. Values are clipped to [0, 1]; a cell with zero perimeter
    (a single pixel) gets 1.0 and an id absent from ``masks`` gets 0.0.

    Parameters
    ----------
    masks
        Integer mask array.
    cell_ids
        Cell IDs to compute circularity for (default: all non-zero labels,
        ascending).

    Returns
    -------
    array
        Circularity values, in the order of ``cell_ids``.
    """
    from skimage.measure import regionprops

    if cell_ids is None:
        cell_ids = np.unique(masks)
        cell_ids = cell_ids[cell_ids != 0]

    by_label = {r.label: (r.area, r.perimeter) for r in regionprops(np.asarray(masks))}
    circularity = np.zeros(len(cell_ids), dtype=float)
    for i, cid in enumerate(cell_ids):
        if cid not in by_label:
            continue
        area, perimeter = by_label[cid]
        circularity[i] = 1.0 if perimeter == 0 else 4 * np.pi * area / perimeter**2

    return np.clip(circularity, 0.0, 1.0)


def merge_tiled_masks(
    tile_masks: list[tuple[NDArray, tuple[int, int]]],
    output_shape: tuple[int, int],
    overlap: int,
    min_overlap_area: float = 0.5,
) -> NDArray:
    """
    Merge tiled segmentation masks into a single mask.

    Handles cells that span tile boundaries by matching based on overlap.

    Parameters
    ----------
    tile_masks
        List of (mask_array, (y_offset, x_offset)) tuples.
    output_shape
        Shape of output mask (H, W).
    overlap
        Overlap between tiles in pixels.
    min_overlap_area
        Minimum overlap fraction to consider cells as same.

    Returns
    -------
    array
        Merged mask array.
    """
    output = np.zeros(output_shape, dtype=np.int32)
    next_cell_id = 1

    # Map from tile cell IDs to global cell IDs
    cell_id_maps = []

    for _tile_idx, (tile_mask, (y_off, x_off)) in enumerate(tile_masks):
        h, w = tile_mask.shape
        cell_id_map = {}

        # Get region in output that this tile covers
        y_end = min(y_off + h, output_shape[0])
        x_end = min(x_off + w, output_shape[1])

        # Check existing cells in overlapping region
        existing = output[y_off:y_end, x_off:x_end]

        for cell_id in np.unique(tile_mask):
            if cell_id == 0:
                continue

            cell_mask = tile_mask[: y_end - y_off, : x_end - x_off] == cell_id
            cell_area = np.sum(cell_mask)

            # Check for matching existing cells
            matched = False
            for existing_id in np.unique(existing[cell_mask]):
                if existing_id == 0:
                    continue

                # Check overlap
                existing_mask = existing == existing_id
                overlap_area = np.sum(cell_mask & existing_mask)
                overlap_ratio = overlap_area / cell_area

                if overlap_ratio >= min_overlap_area:
                    # Match to existing cell
                    cell_id_map[cell_id] = existing_id
                    matched = True
                    break

            if not matched:
                # New cell
                cell_id_map[cell_id] = next_cell_id
                next_cell_id += 1

        cell_id_maps.append(cell_id_map)

        # Write to output using mapped IDs
        for orig_id, new_id in cell_id_map.items():
            mask = tile_mask[: y_end - y_off, : x_end - x_off] == orig_id
            output[y_off:y_end, x_off:x_end][mask] = new_id

    return output


def expand_masks(
    masks: NDArray,
    expansion: int = 5,
) -> NDArray:
    """
    Expand cell masks by a fixed number of pixels.

    Useful for creating cytoplasm masks from nuclear masks.

    Parameters
    ----------
    masks
        Integer mask array.
    expansion
        Number of pixels to expand each cell.

    Returns
    -------
    array
        Expanded mask array.
    """
    from scipy.ndimage import distance_transform_edt

    expanded = np.zeros_like(masks)

    for cell_id in np.unique(masks):
        if cell_id == 0:
            continue

        cell_mask = masks == cell_id

        # Compute distance transform from cell boundary
        dist = distance_transform_edt(~cell_mask)

        # Expand where distance is within expansion and no other cell
        expand_region = (dist <= expansion) & (expanded == 0)
        expanded[expand_region] = cell_id

    return expanded


def filter_by_size(
    masks: NDArray,
    min_size: int = 0,
    max_size: int | None = None,
) -> NDArray:
    """
    Filter cells by size.

    Parameters
    ----------
    masks
        Integer mask array.
    min_size
        Minimum cell size in pixels.
    max_size
        Maximum cell size in pixels.

    Returns
    -------
    array
        Filtered mask array.
    """
    cell_ids = np.unique(masks)
    cell_ids = cell_ids[cell_ids != 0]

    areas = compute_areas(masks, cell_ids)

    # Find cells to keep
    keep = areas >= min_size
    if max_size is not None:
        keep &= areas <= max_size

    # Create filtered mask
    filtered = np.zeros_like(masks)
    for cid, keep_cell in zip(cell_ids, keep):
        if keep_cell:
            filtered[masks == cid] = cid

    # Relabel to be contiguous
    unique_kept = np.unique(filtered)
    unique_kept = unique_kept[unique_kept != 0]

    relabeled = np.zeros_like(filtered)
    for new_id, old_id in enumerate(unique_kept, start=1):
        relabeled[filtered == old_id] = new_id

    return relabeled


def remove_edge_cells(
    masks: NDArray,
    edge_buffer: int = 0,
) -> NDArray:
    """
    Remove cells touching image edges.

    Parameters
    ----------
    masks
        Integer mask array.
    edge_buffer
        Additional buffer from edges.

    Returns
    -------
    array
        Mask with edge cells removed.
    """
    h, w = masks.shape

    # Find cells touching edges
    edge_cells = set()

    # Top and bottom edges
    edge_cells.update(np.unique(masks[: edge_buffer + 1, :]))
    edge_cells.update(np.unique(masks[-(edge_buffer + 1) :, :]))

    # Left and right edges
    edge_cells.update(np.unique(masks[:, : edge_buffer + 1]))
    edge_cells.update(np.unique(masks[:, -(edge_buffer + 1) :]))

    # Remove background from set
    edge_cells.discard(0)

    # Create filtered mask
    filtered = masks.copy()
    for cid in edge_cells:
        filtered[masks == cid] = 0

    return filtered
