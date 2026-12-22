"""Measure matches between localized bright and dark contrast in the same transmitted-light field."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree


def matching_size(bright, dark, distance):
    """Count distinct paired spots inside the fixed tolerance, allowing reassigned matches."""
    if len(bright) == 0 or len(dark) == 0:
        return 0
    neighbors = cKDTree(bright).query_ball_tree(cKDTree(dark), distance)
    sizes = np.fromiter((len(items) for items in neighbors), int)
    n = int(sizes.sum())
    if not n:
        return 0
    rows = np.repeat(np.arange(len(bright)), sizes)
    cols = np.fromiter((j for items in neighbors for j in items), int, count=n)
    graph = coo_matrix(
        (np.ones(n, dtype=bool), (rows, cols)), shape=(len(bright), len(dark))
    ).tocsr()
    matches = maximum_bipartite_matching(graph, perm_type="column")
    return int(np.count_nonzero(matches >= 0))


def capture(bright, dark, matched):
    if min(bright, dark, matched) < 0 or matched > min(bright, dark):
        raise ValueError("Invalid pair overlap")
    return {
        "bright": bright,
        "dark": dark,
        "matched": matched,
        "union": bright + dark - matched,
        "chapman": (bright + 1) * (dark + 1) / (matched + 1) - 1,
    }


def peaks(signal, radius):
    selected = (signal > 2) & (
        signal == ndimage.maximum_filter(signal, size=2 * radius + 1)
    )
    labels, n = ndimage.label(selected)
    if n == 0:
        return np.empty((0, 2))
    # A saturated plateau contributes one location, independent of its pixel area.
    return np.array(ndimage.center_of_mass(selected, labels, np.arange(1, n + 1)))


def optical_summaries(source):
    image = np.asarray(source, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 32 or not np.isfinite(image).all():
        raise ValueError("Expected finite native single-plane image")
    scale = min(1.0, 512 / max(image.shape))
    if scale < 1:
        image = ndimage.zoom(image, scale, order=1, prefilter=False)
    low, high = np.percentile(image, [1, 99])
    image = np.clip((image - low) / max(float(high - low), 1e-8), -2, 3)
    features = {}
    for radius in (2, 4, 8):
        band = ndimage.gaussian_filter(image, radius / 2) - ndimage.gaussian_filter(
            image, 1.5 * radius
        )
        centered = band - np.median(band)
        signal = centered / max(float(np.median(np.abs(centered))) * 1.4826, 0.008)
        bright, dark = peaks(signal, radius), peaks(-signal, radius)
        shifted = dark.copy()
        shifted[:, 1] = (shifted[:, 1] + image.shape[1] // 2) % image.shape[1]
        for multiple in (1, 2):
            for name, coordinates in (("real", dark), ("shift", shifted)):
                overlap = matching_size(bright, coordinates, multiple * radius)
                measurements = capture(len(bright), len(dark), overlap)
                features.update(
                    {
                        f"match_{name}_r{radius}_m{multiple}_{k}": v
                        for k, v in measurements.items()
                    }
                )
    return features
