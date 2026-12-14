"""Local, metric-width cleanup of residuals left by a facade subtraction."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi


def clip_facade_residuals(
    kept: np.ndarray,
    cut: np.ndarray,
    *,
    pixel_spacing: tuple[float, float],
    roof: np.ndarray | None = None,
    context: np.ndarray | None = None,
    facade: np.ndarray | None = None,
    facade_threshold: float = 0.5,
    protect_window_border: bool = False,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return a proposed subset of the post-E3 mask and an audit of candidate pixels.

    A metric opening identifies narrow protrusions and fragments. A proposal
    must follow the new cut, be elongated, and satisfy the available roof and
    facade evidence. Without score rasters the result is a geometry-only proposal.
    """
    if kept.ndim != 2 or kept.shape != cut.shape or np.any(kept & cut):
        raise ValueError("Facade residual masks must be equal-size, disjoint 2D arrays")
    dy, dx = map(float, pixel_spacing)
    if not (math.isfinite(dy) and math.isfinite(dx) and dy > 0 and dx > 0):
        raise ValueError("Positive metric pixel spacing is required")
    evidence = (roof, context, facade)
    use_scores = all(p is not None for p in evidence)
    if any(p is not None for p in evidence) and (
        not use_scores or any(p.shape != kept.shape for p in evidence)
    ):
        raise ValueError("Roof, context and facade score grids must all match the masks")

    receipt = dict(proposed_pixels=0, rejected_pixels=0, proposed_parts=0)
    if not cut.any() or not kept.any():
        return kept, receipt

    radius_m = 0.70
    ny, nx = int(radius_m / dy), int(radius_m / dx)
    # The source must resolve the thickness test in both axes.
    if min(nx, ny) < 1:
        return kept, receipt
    connectivity = ndi.generate_binary_structure(2, 1)
    padded = np.pad(kept, 1, constant_values=False)
    distance = ndi.distance_transform_edt(padded, sampling=(dy, dx))[1:-1, 1:-1]
    thick_centers = distance > radius_m
    if not thick_centers.any():
        return kept, receipt
    core = ndi.distance_transform_edt(~thick_centers, sampling=(dy, dx)) <= radius_m

    near_cut = ndi.distance_transform_edt(~cut, sampling=(dy, dx)) <= 0.85
    residue, _ = ndi.label(kept & ~core, structure=connectivity)
    proposed = np.zeros_like(kept)
    for label, bounds in enumerate(ndi.find_objects(residue), start=1):
        piece = residue[bounds] == label
        rows, cols = np.nonzero(piece)
        n = len(rows)
        if protect_window_border and (
            bounds[0].start == 0 or bounds[1].start == 0
            or bounds[0].stop == kept.shape[0] or bounds[1].stop == kept.shape[1]
        ):
            continue
        if n < 4 or np.count_nonzero(near_cut[bounds] & piece) < 0.65 * n:
            continue
        coordinates = np.column_stack((rows * dy, cols * dx))
        coordinates -= coordinates.mean(axis=0)
        _, axes = np.linalg.eigh(coordinates.T @ coordinates)
        length = float(np.ptp(coordinates @ axes[:, -1])) + min(dx, dy)
        width = n * dx * dy / length
        if length < 1.5 or width > 1.2 or length < 3 * width:
            continue
        if use_scores:
            roof_scores = roof[bounds][piece]
            context_scores = context[bounds][piece]
            facade_scores = facade[bounds][piece]
            strong_roof = (roof_scores >= 0.75) | ((roof_scores >= 0.65) & (context_scores >= 0.85))
            supports_cut = (roof_scores <= 0.65) & (facade_scores >= max(0, facade_threshold - 0.15))
            if strong_roof.any() or np.count_nonzero(supports_cut) < 0.75 * n:
                receipt["rejected_pixels"] += n
                continue
        proposed[bounds] |= piece
        receipt["proposed_parts"] += 1

    n = int(proposed.sum())
    if not n:
        return kept, receipt
    if n > 0.15 * kept.sum():
        receipt.update(rejected_pixels=receipt["rejected_pixels"] + n, proposed_parts=0)
        return kept, receipt

    # A residual may be its own disconnected strip. Removing a connected
    # strip must never split the parent roof into multiple pieces.
    parent, _ = ndi.label(kept, structure=connectivity)
    edited, _ = ndi.label(kept & ~proposed, structure=connectivity)
    parents_of_edited = np.zeros(int(edited.max()) + 1, dtype=parent.dtype)
    remaining = edited > 0
    parents_of_edited[edited[remaining]] = parent[remaining]
    split = np.flatnonzero(np.bincount(parents_of_edited[1:], minlength=int(parent.max()) + 1) > 1)
    if len(split):
        proposed &= ~np.isin(parent, split)
    chosen_count = int(proposed.sum())
    receipt.update(proposed_pixels=chosen_count,
                   rejected_pixels=receipt["rejected_pixels"] + n - chosen_count,
                   proposed_parts=int(ndi.label(proposed, structure=connectivity)[1]))
    return kept & ~proposed, receipt
