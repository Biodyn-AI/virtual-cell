"""Study 762. Transfer a donor gene ranking using only control-sample dispersion."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from scripts import systems_polysomes_agreement as agree
from scripts import systems_polysomes_context_test as previous
from vhcell.systems_field import build_field, losses, _summaries


MODEL = 'mapped.integrated'


def scale(reference, groups):
    if (reference.shape not in ((len(groups), 3, 2), (len(groups), 4, 2))
            or set(groups) != set(range(4)) or not np.isfinite(reference).all()):
        raise ValueError('Expected control pairs only')
    gap = reference[:, :, 1]-reference[:, :, 0]
    s = np.empty(len(gap))
    for k in range(4):
        # Only the other chromosomes set the amplitude for any given test gene.
        x = gap[groups != k]
        pairs = np.stack([x[:, i]-x[:, j] for i, j in combinations(range(x.shape[1]), 2)])
        mad = np.median(abs(pairs-np.median(pairs, axis=1, keepdims=True)))
        s[groups == k] = mad/ndtri(.75)/np.sqrt(x.shape[1])
    if not np.all(s > 0):
        raise ValueError('Cannot estimate a positive control dispersion')
    return s


def normal_scores(x):
    return ndtri((rankdata(x)-.5)/len(x))


def forecasts(donor, destination, origin_scale, target_scale):
    """No recipient contrast or per-gene reference enters this function."""
    if {donor['site'], destination} != {'Trento', 'Brown'}:
        raise ValueError('Only transfer between laboratories is allowed')
    raw = {'measured':donor['y'], **donor['forecasts']}
    mapped = {'mapped.'+k:.2*target_scale*normal_scores(x) for k, x in raw.items()}
    ranked = normal_scores(raw['integrated'])
    estimates = {**raw, **mapped}
    for size in (.05, .1, .15, .25, .35, .50, 1.):
        estimates[f'amplitude.{size:.2f}'] = size*target_scale*ranked
    estimates['origin_scale'] = .2*origin_scale*ranked
    estimates['ratio'] = raw['integrated']*(target_scale/origin_scale)
    estimates['shrunk_ratio'] = .2*estimates['ratio']
    if len(raw) != 147 or len(estimates) != 304:
        raise ValueError('Incomplete transfer roster')
    return estimates


def resample(n, draws):
    weights = np.zeros((1+n+draws, n))
    weights[0] = 1.
    weights[1:n+1] = 1.-np.eye(n)
    pick = np.random.default_rng(762).integers(n, size=(draws, n))
    np.add.at(weights[n+1:], (np.arange(draws)[:, None], pick), 1.)
    return weights


def minimum(totals, counts, weights, idx):
    """Keep the average winner plus all methods better on any chromosome."""
    winner = idx[totals.sum(0)[idx].argmin()]
    keep = idx[np.any(totals[:, idx] < totals[:, winner, None], axis=0) | (idx == winner)]
    best = np.full(len(weights), np.inf)
    for i in range(0, len(keep), 96):
        selected = keep[i:i+96]
        np.minimum(best, (weights @ totals[:, selected]).min(1), out=best)
    return best/(weights @ counts), int(winner), len(keep)


def selections(labels, spec):
    i = labels.index(MODEL)
    left, right = np.array([s[:2] for s in spec]).T
    own = (left == i) | (right == i)
    single = left == right
    sets = dict(field=~own, singles=~own & single, pairs=~own & ~single,
                raw=(left < 147) & (right < 147),
                mapped=~own & (left >= 147) & (right >= 147) & (left < 294) & (right < 294),
                own_pairs=own & ~single)
    return {key:np.flatnonzero(mask) for key, mask in sets.items()}


def summaries(totals, counts, labels, names, subsets, draws):
    width = len(counts)
    weights = resample(width, draws)
    idx = labels.index(MODEL)
    size = weights @ counts
    chosen = (weights @ totals[:,idx])/size
    comparisons = [i for i in range(len(labels)) if i != idx]
    records = []
    for start in range(0, len(comparisons), 32):
        cols = comparisons[start:start+32]
        keys = [labels[i] for i in cols]
        values = (weights @ totals[:, cols])/size[:, None]
        records.extend(_summaries(keys, chosen, values, keys, [1]*len(keys), width, draws, MODEL))
    for key, group in subsets.items():
        best, winner, retained = minimum(totals, counts, weights, group)
        row = next(_summaries([key], chosen, best[:, None], [names[winner]],
                              [len(group)], width, draws, MODEL))
        records.append(dict(row, retained=retained))
    return {row['comparison']:row for row in records}



def assess(dest, donor, recipient, center, estimates):
    truth = recipient['y']
    chrom = donor['chromosome']
    order = np.unique(chrom).tolist()
    labels = list(estimates)
    pred = np.stack(list(estimates.values()))
    names, spec = build_field(labels)
    totals, counts = losses(truth[:, None], pred[:, :, None], chrom, order, spec)
    np.testing.assert_allclose(totals[:, :len(labels)].sum(0)/len(truth),
                               np.abs(pred-truth).mean(1), atol=1e-12)
    groups = selections(labels, spec)
    key = donor['site']+'_'+center
    packet = dest/(key+'.npz')
    with packet.open('xb') as f:
        np.savez_compressed(f, totals=totals, counts=counts, labels=labels, forecasts=pred,
                            genes=donor['genes'], chromosome=chrom)
    results = {}
    for draws in (16384, 65536):
        previous.normal_pressure()
        results[draws] = summaries(totals, counts, labels, names, groups, draws)
        print(key, draws, results[draws]['field']['gain_pct'], flush=True)
        if results[draws]['field']['gain'] <= 0.:
            break
    return dict(to=recipient['site'], chromosomes=order, pin=previous.digest(packet),
                alternatives=len(groups['field']), runs=results)


def main(dest):
    root = dest.parent/agree.SOURCE
    lock = previous.check_lock(root, agree.LOCK)
    path = root/'forecasts/frozen.json'
    if previous.digest(path) != agree.FROZEN:
        raise ValueError('Forecast digest mismatch')
    release = json.loads(path.read_bytes())
    scales = {}
    for lab in previous.SITES:
        packet = previous.private_packet(root.parent, lab, agree.LOCK, agree.ACQUISITION)
        common = packet['common']
        groups = previous.split_axis(packet['chromosome'][common])
        scales[lab] = scale(packet['levels'][common, :, 0], groups)
        del packet
    panels = {}
    for center in agree.CENTERS:
        a, b = [agree.load(root, site, center, release, lock['methods']) for site in previous.SITES]
        agree.align(a, b)
        panels[center] = {}
        for src, dst in ((a, b), (b, a)):
            previous.normal_pressure()
            origin, target = src['site'], dst['site']
            panel = forecasts(src, target, scales[origin], scales[target])
            panels[center][origin] = assess(dest, src, dst, center, panel)
    def positive(row):
        return min(row['gain'], row['lower_97_5'], *row['omissions']) > 0.
    passed = {key:all(positive(run[key]) for p in panels['training'].values()
                      for run in p['runs'].values())
              for key in panels['training']['Trento']['runs'][16384]}
    with (dest/'scores.json').open('x') as out:
        print(json.dumps(dict(study=762, descriptive=True, source=agree.FROZEN, panels=panels,
                              passes=passed, scale_ranges={k:[v.min(), v.max()] for k,v in scales.items()}),
                         allow_nan=False, separators=(',', ':')), file=out)
    print(previous.digest(dest/'scores.json'))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
