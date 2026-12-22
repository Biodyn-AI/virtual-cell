"""Predict RNA read-fraction quantiles from three early counts and historical errors."""

import argparse
import csv
import sys

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from repeat_rna_fraction_intervals import empirical_quantiles, fraction_scale


def _features(counts, center):
    counts = np.asarray(counts, dtype=float)
    if (counts.shape != (len(center), 3, 2) or not np.isfinite(counts).all()
            or np.any(counts < 0) or np.any(counts != np.floor(counts))
            or np.any(counts[:, :, 0] > counts[:, :, 1])):
        raise ValueError("Provide three pairs of integer labeled and total counts per observation")
    scale = fraction_scale(center, counts[:, -1, 1], "capped")
    return np.column_stack((np.log1p(counts.reshape(len(center), 6)), center, scale)), scale


def predict_intervals(counts, center, observed, query_counts, query_center, levels, *,
                      neighbors=256, signed=True):
    """Return one row per query gene and one column per requested quantile.

    Counts have dimensions (observations, three early clocks, labeled/total).
    Centers are point predictions for the desired horizon. Only the calibration
    genes supply observed outcomes. Scale features using those genes alone.
    """
    center, observed, query_center, levels = [
        np.asarray(a, dtype=float) for a in (center, observed, query_center, levels)]
    if (any(a.ndim != 1 or not a.size or not np.isfinite(a).all()
            or np.any((a < 0) | (a > 1)) for a in (center, observed, query_center, levels))
            or center.shape != observed.shape):
        raise ValueError("Provide finite aligned calibration fractions, query centers and quantile levels")
    if not isinstance(neighbors, (int, np.integer)) or not 1 <= neighbors <= len(center):
        raise ValueError("The neighbor count must be between one and the calibration set size")
    train, scale = _features(counts, center)
    query, query_scale = _features(query_counts, query_center)
    scaler = StandardScaler().fit(train)
    # Use the same full distance ordering as the frozen benchmark at tied boundaries.
    lookup = NearestNeighbors(n_neighbors=len(train)).fit(scaler.transform(train))
    errors = (observed - center) / scale
    probabilities = levels if signed else np.abs(2 * levels - 1)
    if not signed:
        errors = np.abs(errors)

    forecasts = np.empty((len(query_center), len(levels)))
    for start in range(0, len(query), 256):
        block = slice(start, start + 256)
        order = lookup.kneighbors(scaler.transform(query[block]), return_distance=False)
        offsets = np.quantile(errors[order[:, :neighbors]], probabilities, axis=1).T
        if not signed:
            offsets *= np.sign(levels - .5)
        forecasts[block] = np.clip(query_center[block, None] + query_scale[block, None] * offsets, 0, 1)
    return forecasts


def predict_locally_centered_intervals(counts, center, observed, query_counts, query_center, levels, *,
                                      neighbors=256):
    """Correct the central prediction locally while retaining the global counting-noise shape."""
    median = predict_intervals(counts, center, observed, query_counts, query_center, [.5],
                               neighbors=neighbors)
    train_scale = fraction_scale(center, np.asarray(counts)[:, -1, 1], "capped")
    query_scale = fraction_scale(query_center, np.asarray(query_counts)[:, -1, 1], "capped")
    global_quantiles = empirical_quantiles(center, observed, train_scale, query_center,
                                           query_scale, levels)
    # Carry the bounded global offsets, including ties at zero and one.
    return np.clip(median + global_quantiles - np.asarray(query_center)[:, None], 0, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", help="NPZ containing counts, center and observed")
    parser.add_argument("query", help="NPZ containing counts, center and unique ids")
    parser.add_argument("--neighbors", type=int, default=256)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--symmetric", action="store_true", help="Preserve the supplied center as the median")
    mode.add_argument("--global-shape", action="store_true", help="Combine a local median with global error quantiles")
    args = parser.parse_args(argv)
    levels = np.arange(1, 20) / 20
    with np.load(args.calibration, allow_pickle=False) as train, np.load(args.query, allow_pickle=False) as query:
        ids = query["ids"]
        if ids.shape != query["center"].shape or len(set(ids)) != len(ids):
            raise ValueError("Provide one unique identifier for each query")
        inputs = (train["counts"], train["center"], train["observed"], query["counts"], query["center"], levels)
        if args.global_shape:
            forecasts = predict_locally_centered_intervals(*inputs, neighbors=args.neighbors)
        else:
            forecasts = predict_intervals(*inputs, neighbors=args.neighbors, signed=not args.symmetric)
    writer = csv.writer(sys.stdout)
    writer.writerow(["id", *[f"q{int(round(level * 100)):02d}" for level in levels]])
    writer.writerows([key, *row] for key, row in zip(ids, forecasts, strict=True))


if __name__ == "__main__":
    main()
