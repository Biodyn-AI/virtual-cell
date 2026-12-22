"""Prediction-only calibration for study 323 on precomputed upstream estimates."""
import argparse
from pathlib import Path

import numpy as np

from scripts.repeat_percentile_cell_weights import BASE, components, fit, local_stats
from scripts.repeat_percentile_feedback import feedback
from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile


def train(products):
    """Fit the single six-cohort rule with no receiving cohort in the products."""
    if len(products) != 6 or any(v.shape != (193,193) for v in products.values()):
        raise ValueError('Require the six study 323 training products')
    # The existing fitter always excludes its last, designated receiving cohort.
    return fit({**products, None: np.full((193,193), np.nan)}, None, len(BASE))


def _validate(packet):
    if set(packet) != {'x', 'y', 'query', 'ids', 'ref', 'labels', 'forecasts', 'held'}:
        raise ValueError('Supply only paired examples, visible queries and their upstream predictions')
    if packet['labels'].tolist() != BASE:
        raise ValueError('The 71 expert names must match the study 323 ordering')
    ref, ids = packet['ref'], packet['ids']
    n = len(packet['query'])
    if (ref.shape != (128,) or ids.shape != (n,) or ref.dtype.kind not in 'Uiu'
            or ids.dtype.kind != ref.dtype.kind or len(set(ref) | set(ids)) != n+128):
        raise ValueError('Require distinct reference and query IDs within a specimen')
    if (packet['x'].shape != (128,6) or packet['y'].shape != (128,6)
            or packet['query'].shape != (n,6) or n < 2):
        raise ValueError('Require 128 pairs and at least two queries with six channels')
    for key in ('x', 'y', 'query'):
        x = packet[key]
        if x.dtype.kind not in 'ui' or x.min() < 0:
            raise ValueError('Counts must be nonnegative integers')
    if not packet['query'].any(1).all():
        raise ValueError('Select queries with positive visible-channel totals before forecasting')
    if packet['forecasts'].shape != (len(BASE), n, 6) or packet['held'].shape != (2,128,6):
        raise ValueError('Require aligned expert predictions and two held-reference predictions')


def estimate(packets, weights):
    """Use one bank per laboratory. No receiving query labels enter a fit."""
    if (len(packets) < 2 or weights.shape != (193,) or not np.isfinite(weights).all()
            or abs(weights[:len(BASE)].sum()-1.) > 1.e-9):
        raise ValueError('Need a multi-person bank and normalized coefficients')
    queries, counts, held = [], [], []
    for packet in packets:
        _validate(packet)
        p = packet['forecasts']
        queries.append((packet['query'], p[BASE.index('context96')], p[BASE.index('cross_matched')]))
        counts.append(packet['x'])
        # Reference truth is computed inside each 32-cell held group. The unused
        # second historical channel was a network control, never a feature.
        control, matched = packet['held']
        truth = np.vstack([percentile(block) for block in np.split(packet['y'], 4)])
        held.append(np.stack([control, control, matched, truth]))
    corrections = feedback(np.stack(counts), np.stack(held), queries)
    out = []
    for packet, extra in zip(packets, corrections, strict=True):
        local = local_stats(packet['x'], packet['y'], packet['query'])
        base = components(packet['forecasts'], BASE, local)
        out.append(project((np.dstack((base, extra)) @ weights).clip(0,1)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('participants', type=Path, nargs='+')
    args = parser.parse_args()
    if len({p.stem for p in args.participants}) != len(args.participants):
        parser.error('Supply one file with a distinct name per participant')
    packets = []
    for path in args.participants:
        with np.load(path, allow_pickle=False) as record:
            packets.append(dict(record))
    estimates = estimate(packets, np.load(args.weights, allow_pickle=False))
    args.destination.mkdir(parents=True, exist_ok=False)
    for path, packet, pred in zip(args.participants, packets, estimates, strict=True):
        np.savez(args.destination/(path.stem+'.npz'), ids=packet['ids'], ranks=pred)


if __name__ == '__main__':
    main()
