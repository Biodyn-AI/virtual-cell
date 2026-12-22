"""Supplementary sensitivity to continuous two-rival mixtures in studies 219–221."""
import argparse
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


DRAWS = 8192
TOL = 2e-11


def reconstruct(scores, names):
    """For weight w on A the loss is w A + (1-w) B - w(1-w) D."""
    n = next((i for i, key in enumerate(names) if '+' in key), 0)
    if (n < 2 or scores.ndim != 2 or len(scores) < 2 or scores.shape[1] != len(names)
            or not np.isfinite(scores).all() or scores.min() < 0 or len(set(names)) != len(names)
            or '+' in names[-1]):
        raise ValueError('Invalid primary score table')
    pairs = [a + '+' + b for a, b in combinations(names[:n], 2)]
    if names[n:-1] != [tag + k for tag in ('', '25:', '75:') for k in pairs]:
        raise ValueError('Different competitor or mixture order')
    i, j = np.triu_indices(n, 1)
    left, right = scores[:, i], scores[:, j]
    midpoint, first, last = np.split(scores[:, n:-1], 3, axis=1)
    distance = 2*(left + right) - 4*midpoint
    a, b = np.sqrt(left), np.sqrt(right)
    if np.any(distance < (a-b)**2 - TOL) or np.any(distance > (a+b)**2 + TOL):
        raise ValueError('Inconsistent squared distances')
    distance = distance.clip(min=0.)
    residuals = {}
    for w, stored in [(.25, first), (.75, last)]:
        expected = w*left + (1-w)*right - w*(1-w)*distance
        residuals[str(int(w*100))] = float(np.abs(expected-stored).max())
    if max(residuals.values()) > TOL:
        raise ValueError('Different archived quarter mixtures')
    return scores[:, :n], i, j, distance, residuals


def fit(left, right, distance):
    """Fit one shared weight per candidate pair after averaging over people."""
    difference = right - left
    slope = np.divide(difference, distance, out=np.sign(difference), where=distance > 0)
    w = np.clip(.5 + .5*slope, 0., 1.)
    loss = w*left + (1-w)*right - w*(1-w)*distance
    return np.maximum(loss, 0.), w


def resample(counts, singles, i, j, distances, chunk):
    """Bound memory by batching draws. Use direct contractions without BLAS worker threads."""
    values = np.empty(len(counts))
    for k in range(0, len(counts), chunk):
        frequency = counts[k:k+chunk]
        means = np.einsum('dk,ki->id', frequency, singles, optimize=False)
        distance = np.einsum('dk,kp->pd', frequency, distances, optimize=False)
        fitted, _ = fit(means[i], means[j], distance)
        values[k:k+chunk] = fitted.min(0)
    return values


def assess(row, seed, *, draws=DRAWS, chunk=64):
    if draws < 1 or chunk < 1:
        raise ValueError('Expected positive draw and chunk sizes')
    scores, names = np.asarray(row['scores'], dtype=float), row['methods']
    singles, i, j, distances, errors = reconstruct(scores, names)
    n = len(scores)
    stats = row['primary']
    means = scores.mean(0)
    winner = names.index(stats['winner'])
    if (len(row['donors']) != n or len(set(row['donors'])) != n or stats['competitors'] != len(names)-1
            or winner == len(names)-1 or means[winner] > means[:-1].min() + TOL
            or abs(means[winner] - stats['rival_loss']) > TOL or abs(means[-1] - stats['loss']) > TOL):
        raise ValueError('Different participant roster or registered point result')
    grid = dict(winner=names[winner], rival_loss=float(means[winner]), rank=stats['rank'],
                gain=float(means[winner]-means[-1]))
    grid['percent'] = 100*grid['gain']/grid['rival_loss'] if grid['rival_loss'] > 0 else None
    fitted, w = fit(means[i], means[j], distances.mean(0))
    best = int(fitted.argmin())
    a, b, weight = int(i[best]), int(j[best]), float(w[best])
    rival = weight*singles[:, a] + (1-weight)*singles[:, b] - weight*(1-weight)*distances[:, best]
    gains = rival - scores[:, -1]
    if abs(rival.mean()-fitted[best]) > TOL or fitted[best] > grid['rival_loss'] + TOL:
        raise ValueError('Inconsistent continuous optimum')

    counts = np.random.default_rng(seed).multinomial(n, [1/n]*n, draws) / n
    reference = resample(counts, singles, i, j, distances, chunk)
    delta = reference - np.einsum('dk,k->d', counts, scores[:, -1], optimize=False)
    limits = [.0125, .9875]
    relative = (dict(interval97_5=np.quantile(100*delta/reference, limits).tolist())
                if reference.min() > 0 else None)
    loss, gain = float(fitted[best]), float(gains.mean())
    return dict(seed=seed, donors=n, pairs=len(i), grid=grid, pair=[names[a], names[b]], weight_first=weight,
                loss=float(means[-1]), rival_loss=loss, gain=gain, percent=100*gain/loss if loss > 0 else None,
                interval97_5=np.quantile(delta, limits).tolist(), percent_uncertainty=relative,
                grid_loss_reduction=grid['rival_loss']-loss, max_quarter_errors=errors,
                wins=int((gains > TOL).sum()), ties=int((abs(gains) <= TOL).sum()),
                losses=int((gains < -TOL).sum()), donor_gains_vs_point_rival=gains.tolist())


def run(paths, draws=DRAWS):
    comparisons, rosters = {}, {}
    for protocol, path in zip((219, 220, 221), paths, strict=True):
        with gzip.open(path) as stream:
            report = json.load(stream)
        nominee = 'pattern' if protocol == 221 else 'matched'
        if (report['protocol'] != protocol or report['nominee'] != nominee
                or set(report['sites']) != {'CAVA', 'Immuno'}):
            raise ValueError('Different study or site')
        sites = {}
        for site, row in report['sites'].items():
            roster = (row['donors'], row['pools'])
            if rosters.setdefault(site, roster) != roster or row['methods'][-1] != nominee:
                raise ValueError('Different site participants or nominee')
            sites[site] = assess(row, protocol, draws=draws)
        with path.open('rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        comparisons[str(protocol)] = dict(sites=sites, sha256=sha, nominee=nominee)
        del report, row
    return dict(supplementary=True, draws=draws, tolerance=TOL, comparisons=comparisons,
                scope='Each rival pair gets one fitted weight across a site. Each draw refits and reselects. '
                      'Wins compare the nominee with the fixed site winner. Gains favor the nominee.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('paths', nargs=3, type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = run(args.paths)
    with args.output.open('x') as out:
        json.dump(summary, out, indent=2, allow_nan=False)
        out.write('\n')
