"""Reconstruct the ten 1037 forecasts from signed calibration cells and 991 outputs only."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from scripts.five_expected_rank_run import checked, check, read, write, digest
from scripts.systems_protein_coalitions import START, CENTER, source, prior, base


PLAN = 'b16f41f1b43786079b35bcdaceaa8903d5d7ddd5d67d429b81ccc3973012f706'
LOCK = '2085e699821da192009b79b6e0532a7f612928c448606ace60e91799a3ec7db9'
NAMES = ['shared1037'] + ['shared1037/' + variant for variant in
    ('joint', 'independent', 'half', 'double', 'reverse', 'displaced', 'tight', 'wide', 'plug')]
DRAWS = np.random.default_rng(1037).standard_exponential((64, 128))


def coordinates(counts):
    logs = np.log1p(counts.astype(float))
    z = (logs - logs.mean(0)) / np.maximum(.3, logs.std(0))
    midpoints = []
    for column in counts.T:
        ordered = np.sort(column)
        limits = ordered.searchsorted(column) + ordered.searchsorted(column, side='right')
        midpoints.append(1.5 * (limits / len(column) - 1))
    return np.column_stack([z.clip(-3, 3), *midpoints])


def ordered(weights, y):
    """Average comparisons via the distribution of a uniformly chosen opponent."""
    pooled = weights.mean(axis=1)
    cdf = np.empty((*pooled.shape, y.shape[1]))
    for j, column in enumerate(y.T):
        order = np.argsort(column)
        sorted_y = column[order]
        # Include all of the mass below a reference count and half the mass tied.
        left = sorted_y.searchsorted(column)
        right = sorted_y.searchsorted(column, side='right')
        sums = np.c_[np.zeros(len(pooled)), np.cumsum(pooled[:, order], axis=1)]
        cdf[:, :, j] = (sums[:, left] + sums[:, right]) / 2
    return (weights @ cdf).mean(0)


def rebuild(x, y, query, anchor):
    check(x.shape == (128, 5) and y.shape == (128, 6) and
          query.shape == (len(anchor), 5) and anchor.shape[1:] == (6,), 'Cell axes')
    coords = coordinates(np.vstack([x, query]))
    dist = cdist(coords[128:], coords[:128], metric='sqeuclidean')
    nearest = np.sort(dist, axis=1)

    def forecasts(neighbor):
        bandwidth = np.maximum(.05, nearest[:, neighbor-1:neighbor] / 3)
        kernel = np.exp(-dist / bandwidth)
        weights = DRAWS[:, None, :] * kernel
        weights /= weights.sum(2, keepdims=True)
        joint = ordered(weights, y)
        # Under independent draws both sides use the marginal reference weights.
        independent = ordered(weights.mean(0, keepdims=True), y)
        return joint, independent, kernel

    joint, independent, kernel = forecasts(12)
    change = joint - independent
    variants = [source.project(anchor + change), joint, independent]
    for shift in (change / 2, change * 2, -change, np.roll(change, 1, axis=0)):
        variants.append(source.project(anchor + shift))
    for k in (6, 24):
        j, i, _ = forecasts(k)
        variants.append(source.project(anchor + (j-i)))
    plug = kernel / kernel.sum(1, keepdims=True)
    return np.stack([*variants, ordered(plug[None], y)])


def check_ids(query, reference, earlier, current):
    check(len(reference) == 128 and len(np.unique(np.r_[reference, query])) == 128 + len(query),
          'Duplicate query or reference cell')
    check(np.array_equal(query, earlier) and np.array_equal(query, current), 'Query order')


def errors(saved, expected):
    check(saved.shape == expected.shape == (10, len(saved[0]), 6), 'Forecast shape')
    check(np.max(abs(saved.mean(1) - .5)) < 2e-12, 'Rank means')
    differences = np.max(abs(saved - expected), axis=(1, 2))
    check(np.max(differences) < 2e-12, 'Order reconstruction')
    return differences


def panel(root, issued, site, people, pair, record):
    name = site + '.npz'
    with np.load(checked(root/name, issued['files'][name])) as f:
        ids, ends, pred = f['ids'], f['ends'], f['pred']
    check(pred.shape == (10, len(ids), 6) and ends.shape == (len(people),), 'Site axes')
    maximum = np.zeros(10)
    contrast = mean_gap = 0.
    start = 0
    for (person, pin), stop in zip(people.items(), ends, strict=True):
        file = person + '.npz'
        check(start < stop <= len(ids), 'Segment ends')
        with np.load(checked(prior.BANK/'inputs'/file, pin)) as ref, \
             np.load(checked(START/str(pair)/file, record['files'][file])) as old:
            check_ids(ref['ids'], ref['reference_ids'], old['ids'], ids[start:stop])
            expected = rebuild(ref['x'], ref['y'], ref['query'], old['pred'][0])
        saved = pred[:, start:stop]
        maximum = np.maximum(maximum, errors(saved, expected))
        contrast = max(contrast, np.max(abs((saved[1]-saved[2]) - (expected[1]-expected[2]))))
        mean_gap = max(mean_gap, np.max(abs(saved.mean(1) - .5)))
        start = stop
    check(start == len(ids) and contrast < 2e-12, 'Coverage and joint contrast')
    return dict(people=len(people), cells=len(ids), differences=maximum.tolist(),
                contrast_gap=contrast, mean_gap=mean_gap)


def review(root, pin):
    issued = read(checked(root/'issued.json', pin))
    check(issued['study'] == 1037 and issued['plan'] == PLAN and issued['names'] == NAMES, 'Plan')
    check(issued['anchor'] == CENTER and issued['prior'] == prior.MANIFEST and
          issued['lock'] == LOCK, 'Origin')
    checked(prior.REPO/'docs/systems_protein_shared_rank_plan.md', PLAN)
    for line in checked(root/'frozen.sha256', issued['lock']).read_text().splitlines():
        stamp, name = line.split('  ')
        check(name.startswith('repo/') and '..' not in Path(name).parts, 'Model manifest')
        checked(root/name, stamp)
        checked(prior.REPO/name[5:], stamp)

    sites = source.site_map()
    previous = read(checked(START/'issued.json', CENTER))
    check(previous['study'] == 991 and previous['names'][0] == 'orderflow991' and
          previous['sites'] == list(sites), 'Signed 991 source')
    check(set(issued['files']) == {s+'.npz' for s in sites}, 'Cohorts')
    report = {}
    for pair, (names, stamp) in enumerate(zip(base.PAIRS, previous['pairs'], strict=True)):
        record = read(checked(START/str(pair)/'issued.json', stamp))
        check(record['study'] == 991 and record['names'] == previous['names'] and
              record['lock'] == previous['lock'] and record['source'] == source.PINS[pair] and
              record['pair'] == list(names) and set(record['allowed']) == set(sites) - set(names),
              '991 training exclusions')
        for site in names:
            report[site] = panel(root, issued, site, sites[site], pair, record)
            print(site, report[site], flush=True)
    check(list(report) == list(sites) and sum(x['people'] for x in report.values()) == 140 and
          sum(x['cells'] for x in report.values()) == previous['cells'] == 107323, 'Roster')
    checked(root/'issued.json', pin)
    return write(root/'reconstruction/replay.json', dict(study=1037, issued=pin, parent=CENTER,
                 manifest=prior.MANIFEST, names=NAMES, sites=report,
                 reviewer=digest(Path(__file__)), tolerance=2e-12))


if __name__ == '__main__':
    print(review(Path(sys.argv[1]), sys.argv[2]))
