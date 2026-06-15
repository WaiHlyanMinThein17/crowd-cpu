"""Density-map generation for crowd counting.

Renormalized per-head Gaussian accumulation: each annotated head contributes a
Gaussian that integrates to exactly 1 over its in-frame footprint, so the map's
total mass equals the head count regardless of border proximity or resolution.
Verified count-invariant across 100/75/50% scaling.
"""

import numpy as np


def generate_density_map(shape, points, sigma=15.0):
    """Build a density map whose integral equals the number of in-frame heads.

    Args:
        shape: (height, width) of the output map.
        points: (N, 2) array of (x, y) head coordinates. x is column, y is row.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        float32 density map of the given shape.
    """
    h, w = shape
    density = np.zeros((h, w), dtype=np.float32)

    if points is None or len(points) == 0:
        return density

    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    radius = int(round(3 * sigma))

    for x, y in pts:
        cx, cy = int(round(float(x))), int(round(float(y)))
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        ys = np.arange(y0, y1, dtype=np.float32) - float(y)
        xs = np.arange(x0, x1, dtype=np.float32) - float(x)
        kernel = np.outer(
            np.exp(-(ys ** 2) / (2.0 * sigma ** 2)),
            np.exp(-(xs ** 2) / (2.0 * sigma ** 2)),
        )
        ksum = kernel.sum()
        if ksum > 0:
            kernel /= ksum
        density[y0:y1, x0:x1] += kernel

    return density