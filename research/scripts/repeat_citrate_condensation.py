"""Reconstruct the six labelled citrate channels from precursor spectra and citrate M+0."""

import argparse
import json
from pathlib import Path

import numpy as np


def donor_scores(scores, donors):
    """Average specimens from the same donor before averaging over donors."""
    return np.stack([scores[donors == key].mean(axis=0) for key in np.unique(donors)])


def blend_precursors(malate, acetyl):
    """Convolve the 4- and 2-carbon labeling patterns, conserving probability mass."""
    citrate = np.zeros((len(malate), 7))
    for labels in range(3):
        citrate[:, labels:labels + 5] += malate * acetyl[:, labels, None]
    return citrate


def normalized(values):
    total = values.sum(axis=1, keepdims=True)
    return np.divide(values, total, out=np.full_like(values, 1. / values.shape[1]), where=total > 0)


def _check_features(x):
    if (x.ndim != 2 or x.shape[1] != 10 or not np.isfinite(x).all()
            or np.min(x) < 0 or np.max(x) > 1
            or not np.allclose(x[:, :4].sum(axis=1), 1)
            or not np.allclose(x[:, 4:9].sum(axis=1), 1)):
        raise ValueError('Expected normalized lactate M+0…3, malate M+0…4 and citrate M+0')


def fit_condensation(x, y):
    """Calibrate a low-enrichment precursor template on historical specimens only.

    The M+0 of a product of two independently mixed precursors is the product
    of their M+0 fractions. This makes their negative logs additive. The median
    ratio estimates how much of this log depletion comes from oxaloacetate.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    _check_features(x)
    if (y.shape != (len(x), 7) or not np.isfinite(y).all() or np.min(y) < 0
            or not np.allclose(y.sum(axis=1), 1) or not np.allclose(x[:, -1], y[:, 0])):
        raise ValueError('Historical spectra must close and match citrate M+0')
    present = (x[:, 4] < 1) & (x[:, 9] < 1)
    if not present.any():
        raise ValueError('Need historical samples with both malate and citrate labeling')
    log_ratio = np.log(np.maximum(x[present, 4], 1e-10)) / np.log(np.maximum(x[present, 9], 1e-10))
    return {
        'oxaloacetate_share': float(np.clip(np.median(log_ratio), 0, 1)),
        'malate_shape': normalized(x[present, 5:9].sum(axis=0, keepdims=True))[0].tolist(),
        'median_labeled_malate': float(np.median(1 - x[present, 4])),
    }


def predict_citrate(fit, x, *, shape_prior=2., share_prior=1., acetyl_from_lactate=1.):
    """Use bulk malate and lactate as proxies for oxaloacetate and pyruvate.

    Low-enrichment specimens have less stable relative channel intensities.
    The shrinkage mass is a fixed fraction of historical median enrichment.
    The two label sources are apportioned so their predicted M+0 product
    recovers the measured citrate M+0 even when bulk malate labels more.
    """
    x = np.asarray(x, dtype=float)
    _check_features(x)
    if not 0 <= share_prior <= 1 or shape_prior < 0 or not 0 <= acetyl_from_lactate <= 1:
        raise ValueError('Invalid precursor weighting')
    pseudo = shape_prior * fit['median_labeled_malate']
    shape = normalized(x[:, 5:9] + pseudo * np.asarray(fit['malate_shape']))
    citrate_zero = x[:, 9]
    reference = np.power(citrate_zero, fit['oxaloacetate_share'])
    measured = np.maximum(citrate_zero, x[:, 4])
    oaa_zero = share_prior * reference + (1 - share_prior) * measured
    acetyl_zero = np.divide(citrate_zero, oaa_zero, out=np.zeros_like(oaa_zero), where=oaa_zero > 0)
    # Under randomly positioned labels, losing one carbon of a three-carbon
    # substrate leaves one or two heavy carbons with these probabilities.
    single = 2 * (x[:, 1] + x[:, 2]) / 3
    double = x[:, 3] + x[:, 2] / 3
    single_share = np.divide(single, single + double, out=np.zeros_like(single), where=single + double > 0)
    single_share *= acetyl_from_lactate
    acetyl = np.column_stack([acetyl_zero, (1 - acetyl_zero) * single_share,
                              (1 - acetyl_zero) * (1 - single_share)])
    oaa = np.column_stack([oaa_zero, shape * (1 - oaa_zero[:, None])])
    forecast = blend_precursors(oaa, acetyl)
    forecast[:, 0] = citrate_zero
    return forecast


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('inputs', type=Path, help='NPZ with x containing 10 fraction columns')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as panel:
        forecasts = predict_citrate(json.loads(args.model.read_text()), panel['x'])
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, citrate=forecasts)
