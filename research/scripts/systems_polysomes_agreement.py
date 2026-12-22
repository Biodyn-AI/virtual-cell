"""Study 761. A cross-laboratory diagnostic on existing estradiol forecasts."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

from scripts import systems_polysomes_context_test as previous


LOCK = '2451d932be65ac6b95024e805728b0ce5663290432ced8e0a22a815972c46b11'
ACQUISITION = '799604c7f7e30453e45ae4e167232841a16e04d4155612a66b98a883270c435b'
FROZEN = '7ed74bc7f264b6faa3dd1a60bef0d2ba50124290ac909c65e1bd23f97ccecc49'
SOURCE = '2026-12-18-systems-polysomes-context-test'
CENTERS = ('training', 'platform')
CONTROLS = ('696.joint', 'no_architecture', 'assay_only', 'shuffled')


def resample(n, draws):
    # Row zero uses all chromosomes. Subsequent rows omit one, then resample.
    weights = np.zeros((1+n+draws, n))
    weights[0] = 1.
    weights[1:n+1] = 1.-np.eye(n)
    pick = np.random.default_rng(761).integers(n, size=(draws, n))
    np.add.at(weights[n+1:], (np.arange(draws)[:, None], pick), 1.)
    return weights


def correlation(x, y, chrom, weights):
    # Scale fixed midranks to limit cancellation on large panels.
    a, b = [rankdata(v)/len(v)-.5 for v in (x, y)]
    if not np.ptp(a) or not np.ptp(b):
        return np.full(len(weights), np.nan)
    terms = [np.ones_like(a), a, b, a*a, b*b, a*b]
    n, u, v, uu, vv, uv = (weights @ np.column_stack(
        [np.bincount(chrom, weights=t) for t in terms])).T
    aa, bb = uu-u*u/n, vv-v*v/n
    ok = (aa > 1e-14*n) & (bb > 1e-14*n)
    out = np.full(len(n), np.nan)
    out[ok] = (uv[ok]-u[ok]*v[ok]/n)/np.sqrt(aa[ok]*bb[ok])
    return out


def error(x, y, chrom, weights):
    return (weights @ np.bincount(chrom, weights=abs(x-y)))/(weights @ np.bincount(chrom))


def describe(values, width):
    draws = values[width+1:]
    invalid = int((~np.isfinite(draws)).sum())
    def interval(alpha):
        return None if invalid else np.quantile(draws, (alpha, 1.-alpha)).tolist()
    observed = [float(v) if np.isfinite(v) else None for v in values[:width+1]]
    return dict(estimate=observed[0], omissions=observed[1:], undefined=invalid,
                interval_95=interval(.025), interval_97_5=interval(.0125))


def align(donor, recipient):
    if (set((donor['site'], recipient['site'])) != {'Trento', 'Brown'}
            or any(not np.array_equal(donor[k], recipient[k]) for k in ('genes', 'chromosome'))):
        raise ValueError('Require different labs on the identical technical panel')


def average(y, held):
    observed = y.mean(1)
    if not np.allclose(observed, held.mean(1), atol=1e-12, rtol=0.):
        raise ValueError('Rotation average did not recover the complete mean')
    return observed


def load(root, site, center, release, names):
    packet = previous.private_packet(root.parent, site, LOCK, ACQUISITION)
    key = previous.tag((site, 'common', center))
    pred = previous.recover(root/'forecasts'/key, release['receipts'][key], packet, names)
    actual, held = previous.truth(packet, 'common', center)
    mask = packet['common']
    chrom = packet['chromosome'][mask]
    levels = packet['levels'][mask]
    groups = previous.split_axis(chrom)
    arms = np.empty((len(chrom), 2))
    for k in range(4):
        responses = previous.stage.centered_change(levels, groups != k, center=center)
        arms[groups == k] = np.column_stack([responses[f][groups == k].mean(1)
                                            for f in ('total', 'poly')])
    value = average(actual, held)
    np.testing.assert_allclose(arms[:, 1]-arms[:, 0], value, atol=1e-12)
    if len(chrom) != 16150 or len(names) != 146:
        raise ValueError('Changed primary coverage')
    return dict(site=site, genes=packet['genes'][mask], chromosome=chrom, arms=arms,
                y=value, forecasts=dict(zip(names, pred.mean(2), strict=True)))


def compare(donor, recipient):
    align(donor, recipient)
    order, chrom = np.unique(donor['chromosome'], return_inverse=True)
    weights = resample(len(order), 16384)
    def summary(v):
        return describe(v, len(order))

    y = recipient['y']
    zero = error(np.zeros_like(y), y, chrom, weights)
    table, retained = {}, {}
    for key, x in {'measured':donor['y'], **donor['forecasts']}.items():
        signed = correlation(x, y, chrom, weights)
        magnitude = correlation(abs(x), abs(y), chrom, weights)
        mae = error(x, y, chrom, weights)
        table[key] = dict(signed=summary(signed), magnitude=summary(magnitude),
                          mae=summary(mae), versus_zero_pct=summary(100.*(1.-mae/zero)))
        if key in ('integrated', *CONTROLS):
            retained[key] = signed, mae
    integrated, loss = retained['integrated']
    contrasts = {}
    for key in CONTROLS:
        other, rival_loss = retained[key]
        contrasts[key] = dict(delta_signed=summary(integrated-other),
                              gain_pct=summary(100.*(1.-loss/rival_loss)))
    arms = {name:summary(correlation(donor['arms'][:, i], recipient['arms'][:, i], chrom, weights))
            for i, name in enumerate(('total', 'poly'))}
    return dict(to=recipient['site'], chromosomes=order.tolist(), measured_components=arms,
                estimates=table, contrasts=contrasts)


def main(dest):
    root = dest.parent/SOURCE
    bank = root/'forecasts'
    lock = previous.check_lock(root, LOCK)
    if previous.digest(bank/'frozen.json') != FROZEN:
        raise ValueError('Unknown forecasts')
    release = json.loads((bank/'frozen.json').read_bytes())
    if release['data'] != ACQUISITION or release['lock'] != LOCK:
        raise ValueError('Release mismatch')
    panels = {}
    for center in CENTERS:
        previous.normal_pressure()
        a, b = [load(root, site, center, release, lock['methods']) for site in previous.SITES]
        panels[center] = {d['site']:compare(d, r) for d, r in ((a, b), (b, a))}
        print('Completed', center, flush=True)
    path = dest/'estimates.json'
    with path.open('x') as out:
        print(json.dumps(dict(study=761, genes=16150, acquisition=ACQUISITION, forecasts=FROZEN,
                              panels=panels), allow_nan=False, separators=(',', ':')), file=out)
    print(previous.digest(path))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
