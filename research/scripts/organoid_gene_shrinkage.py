"""Estimate per-gene multipliers from nested historical organoid training forecasts."""
import argparse
import io
import sys
import numpy as np


PRIOR_SDS = (0., .125, .25, .5, 1., 2.)


def fit_slopes(deviation, residual, global_slope, prior_sd):
    """Fit centered slopes with a common prior and gene-specific error variance."""
    weights = np.full(deviation.shape[1], global_slope, dtype=float)
    if prior_sd == 0:
        return weights
    observed = np.isfinite(residual) & np.isfinite(deviation)
    count = observed.sum(axis=0)
    safe_count = np.maximum(1, count)
    x = np.where(observed, deviation, 0)
    y = np.where(observed, residual, 0)
    x = np.where(observed, x - x.sum(axis=0) / safe_count, 0)
    y = np.where(observed, y - y.sum(axis=0) / safe_count, 0)
    power = (x*x).sum(axis=0)
    error = y - global_slope*x
    penalty = (error*error).sum(axis=0) / np.maximum(1, count - 1) / prior_sd**2
    valid = (count >= 3) & (power > 1e-14)
    correction = (x*error).sum(axis=0)
    weights[valid] += correction[valid] / (power[valid] + penalty[valid])
    return np.clip(weights, 0, 2)


def select_prior(truth, anchors, deviation, global_slope):
    """Score only predictions for donors withheld from the per-gene slope fit."""
    losses = np.zeros(len(PRIOR_SDS))
    residual = truth - anchors
    donors = np.arange(len(truth))
    for held in donors:
        train = donors != held
        for index, prior in enumerate(PRIOR_SDS):
            slopes = fit_slopes(deviation[train], residual[train], global_slope, prior)
            losses[index] += np.nanmean(abs(residual[held] - slopes*deviation[held])) / len(donors)
    best = np.flatnonzero(losses <= losses.min()+1e-12)[0]
    return PRIOR_SDS[best], losses


def prepare(source, destination):
    import json
    from organoid_trplet import digest
    from organoid_trplet_score import axis_map
    with (source/'training.json').open() as stream:
        training_receipt=json.load(stream)
    with (source/'all/anchor_seal.json').open() as stream:
        anchor_receipt=json.load(stream)
    if digest(source/'training.npz')!=training_receipt['train_sha256'] or digest(source/'all/anchor_forecast.npz')!=anchor_receipt['sha256']:
        raise ValueError('Historical training folds differ from their seals')
    with np.load(source/'training.npz') as train, np.load(source/'all/anchor_forecast.npz') as model:
        genes=model['genes']
        np.savez_compressed(destination,genes=genes,truth=train['train_y'][:,axis_map(train['genes'],genes)],
                            deviation=model['training_deviations'],anchors=model['training_anchor_433'],
                            slope=model['weight_433'])


def fit(source, destination):
    with np.load(source) as model:
        genes = model['genes']
        truth = model['truth'].astype(float)
        deviation = model['deviation'].astype(float)
        anchors = model['anchors'].astype(float)
        slope = float(model['slope'])
    if len(set(genes)) != len(genes) or truth.shape != deviation.shape or truth.shape != anchors.shape or truth.shape[1] != len(genes):
        raise ValueError('Training axes disagree')
    prior, losses = select_prior(truth, anchors, deviation, slope)
    weights = fit_slopes(deviation, truth - anchors, slope, prior)
    np.savez_compressed(destination, genes=genes, weights=weights, prior=prior, grid=PRIOR_SDS,
                        losses=losses, global_slope=slope, donors=len(truth))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='training NPZ, or - for stdin')
    parser.add_argument('destination', help='parameter NPZ, or - for stdout')
    parser.add_argument('--prepare',action='store_true',help='Read the sealed training and nested forecast directory')
    args = parser.parse_args()
    if args.prepare:
        from pathlib import Path
        prepare(Path(args.source),args.destination)
        raise SystemExit(0)
    fit(io.BytesIO(sys.stdin.buffer.read()) if args.source == '-' else args.source,
        sys.stdout.buffer if args.destination == '-' else args.destination)
