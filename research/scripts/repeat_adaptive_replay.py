"""Reproduce the registered family 217 losses, paired comparisons and CSV independently."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from scripts.repeat_adaptive_score import issuance, lineage
from scripts.repeat_additional_keys import SITES
from scripts.repeat_panel_holdout import digest
from scripts.repeat_panel_replay import GRID, conventional, grouped, intervals, shuffled_scores
from scripts.repeat_sparse_keys import TARGETS
from scripts.repeat_sparse_replay import banks, counts, field
from scripts.repeat_sparse_score import summary_row
from scripts.repeat_surface_replay import check, integrate

NEW = ['fixed', 'common', 'sparsity', 'adaptive']
DIRECT = ['pooled', *NEW[:-1]]
ALPHA = .05/(217*218)


def person(parent, root, key, pooled_hash, pooled_loss, rng):
    name = key+'.npz'
    source = parent/'calibration'/name
    with np.load(source) as sample, np.load(parent/'outcomes'/name) as answers:
        ids, y = sample['ids'], answers['y']
        if (ids.shape != (768,) or len(set(ids)) != 768 or not counts(y, (768, 6))
                or not np.array_equal(ids, answers['ids'])):
            raise ValueError('Different query cells or labels')
    with np.load(root/'forecasts'/name) as issued, np.load(parent/'standalone'/name) as prior:
        pooled, cdf = prior['cdf'], issued['cdf']
        if (issued['names'].tolist() != NEW or pooled.shape != (768, 6, 64)
                or sha256(pooled.tobytes()).hexdigest() != pooled_hash
                or not all(np.array_equal(ids, block['ids']) and block['source'].item() == digest(source)
                           for block in (prior, issued))
                or cdf.shape != (4, 768, 6, 64) or cdf.dtype != np.float32
                or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1.e-5)):
            raise ValueError('Changed forecasts or calibration packet')
    # Integrate each marker separately. The first five columns are unmixed losses.
    losses = integrate(np.concatenate((pooled[None], cdf)), y, GRID, 4)
    np.testing.assert_allclose(losses[:, 0], pooled_loss, rtol=0, atol=1e-12)
    return losses[:, 1:5], shuffled_scores(cdf[-1], y, GRID, rng)


def mixtures(row, spec):
    """Reconstruct mixtures by subtracting pairwise forecast dispersion from linear risk."""
    names = row['methods']
    scores = np.asarray(row['scores'])
    columns = [names.index(k) for k in spec['names']]
    weights = np.array([spec['deploy'][k] for k in ('mean', 'minimax')])
    combined = scores[:, columns] @ weights.T
    index = {name: j for j, name in enumerate(names)}
    for i, j in zip(*np.triu_indices(len(columns), 1)):
        a, b = sorted((columns[i], columns[j]))
        midpoint = scores[:, index[names[a]+'+'+names[b]]]
        distance = 2*(scores[:, a]+scores[:, b])-4*midpoint
        combined -= distance[:, None]*(weights[:, i]*weights[:, j])
    return combined


def serial(delta):
    # Center at the minimum so that no exponent can overflow.
    n, m = delta.shape
    scale, low = delta.std(0).clip(1.e-12), delta.min(0)
    shifted = (low-delta)/scale
    lower = low.copy()
    for tilt in np.geomspace(.05, 100, 96):
        bound = np.log(ALPHA/m)/n - np.log(np.exp(tilt*shifted).mean(0))
        lower = np.maximum(lower, low + bound*scale/tilt)
    return float(lower.min())


def verify(loss, names, expected, draws, *, detailed=False):
    """Resample within-donor differences, reselecting a comparator for every draw."""
    delta = loss[:, :-1]-loss[:, [-1]]
    n, m = delta.shape
    fixed = expected.get('every_fixed_rival', {})
    if detailed and set(fixed) != set(names[:-1]):
        raise ValueError('Missing fixed comparisons')
    weights = np.random.default_rng(217).multinomial(n, [1/n]*n, draws)/n
    margin = np.full(draws, np.inf)
    means = loss.mean(0)
    for start in range(0, m, 32):
        block = weights @ delta[:, start:start+32]
        margin = np.minimum(margin, block.min(1))
        if detailed:
            limits = intervals(block)
            for j in range(block.shape[1]):
                k = start+j
                check(dict(loss=means[k], gain=means[k]-means[-1],
                           **{key: values[j] for key, values in limits.items()}), fixed[names[k]])
    reference = margin + weights @ loss[:, -1]
    # Avoid cancellation when a perfect resampled competitor has zero loss.
    near_zero = np.flatnonzero(reference < 1.e-12)
    for start in range(0, len(near_zero), 128):
        subset = near_zero[start:start+128]
        reference[subset] = (weights[subset] @ loss[:, :-1]).min(1)
    best = int(means[:-1].argmin())
    gain = means[best]-means[-1]
    actual = dict(donors=n, competitors=m, seed=217, draws=draws, winner=names[best],
                  rank=1+int((means < means[-1]).sum()), loss=means[-1], rival_loss=means[best],
                  gain=gain, percent=100*gain/means[best] if means[best] else None, **intervals(margin),
                  percent_uncertainty=intervals(100*margin/reference) if reference.min() > 0 else None,
                  serial_alpha=ALPHA, serial_bootstrap_lower=serial(delta),
                  leave_one_gain=[np.delete(delta, i, 0).mean(0).min() for i in range(n)],
                  donor_gains_vs_point_rival=delta[:, best].tolist())
    check(actual, expected)
    if detailed:
        actual['verified_fixed_rivals'] = len(fixed)
    return actual


def site(row, saved, extra, new, shuffled, *, draws=65536, marker_draws=8192):
    methods = row['methods'] + ['mean', 'minimax'] + NEW
    if (len(methods) != 7322 or len(set(methods)) != 7322 or methods != saved['methods']
            or saved['new_methods'] != NEW or set(saved['direct']) != set(DIRECT)
            or set(saved['by_marker']) != set(TARGETS)
            or any(row[k] != saved[k] for k in ('donors', 'pools'))):
        raise ValueError('Inconsistent methods, donors or groups')
    markers = np.concatenate((row['marker_scores'], new), axis=2)
    scores = np.column_stack((row['scores'], extra, new.mean(1)))
    arrays = dict(scores=scores, new_marker_scores=new, shuffle_scores=shuffled)
    if any(v.shape != np.shape(saved[k]) for k, v in arrays.items()):
        raise ValueError('Different archived score dimensions')
    check(arrays, saved)
    pools = row['pools']
    groups = sorted(set(pools))
    info = dict(batches=groups, sizes=[pools.count(k) for k in groups], unit='batch',
                caution='very few batches')
    if any(saved['batch'][k] != v for k, v in info.items()):
        raise ValueError('Incorrect batch grouping')
    public, columns = conventional(methods, methods)
    panels = dict(primary=(scores, methods), batch=(grouped(scores, pools), methods),
                  conventional=(scores[:, columns], public),
                  assignment=(np.c_[shuffled.mean(1), scores[:, -1]], ['random', 'adaptive']))
    verified = {k: verify(*panel, saved[k], draws, detailed=k == 'primary') for k, panel in panels.items()}
    verified['batch'].update(info)
    p = (1 + (shuffled.mean(0) <= scores[:, -1].mean()+1.e-12).sum())/1001
    verified['assignment']['permutation_p'] = float(p)
    check(verified['assignment'], saved['assignment'])
    verified['direct'] = {k: verify(scores[:, [methods.index(k), -1]], [k, 'adaptive'],
                                    saved['direct'][k], draws) for k in DIRECT}
    verified['by_marker'] = {k: verify(markers[:, j], row['methods']+NEW, saved['by_marker'][k], marker_draws)
                             for j, k in enumerate(TARGETS)}
    verified['max_absolute_deltas'] = {k: float(np.abs(v-saved[k]).max()) for k, v in arrays.items()}
    return verified


def table(sites):
    buffer = io.StringIO()
    writer = None
    for label in SITES:
        record = sites[label]
        endpoints = {k: record[k] for k in ('primary', 'batch', 'conventional', 'assignment')}
        endpoints.update({'vs_'+k: record['direct'][k] for k in DIRECT})
        endpoints.update({k: record['by_marker'][k] for k in TARGETS})
        for key, stats in endpoints.items():
            row = summary_row(label, key, stats, protocol=214)
            row['nominee'] = 'adaptive'
            if writer is None:
                writer = csv.DictWriter(buffer, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
    return buffer.getvalue()


def replay(parent, root, archive, supplement, scores):
    with gzip.open(archive) as stream:
        base = json.load(stream)
    with gzip.open(supplement) as stream:
        extra = json.load(stream)
    with gzip.open(scores) as stream:
        saved = json.load(stream)
    prior = json.loads((parent/'replay.json').read_bytes())
    lineage(prior, extra, digest(archive))
    registered = banks(parent, base, protocol=214)
    keys = [key for bank in registered.values() for key in bank['entries']]
    receipt = issuance(root, keys, base['authorization']['utc'])
    header = dict(protocol=217, parent=214, nominee='adaptive', markers=list(TARGETS), grid=GRID.tolist(),
                  parent_scores_sha256=digest(archive), mixtures_sha256=digest(supplement),
                  primary_sites=list(SITES), issued=receipt)
    if set(saved['sites']) != set(SITES) or any(saved[k] != v for k, v in header.items()):
        raise ValueError('Changed study, issuance or parent record')
    fit = Path('results/repeat_minimax_fit.json')
    bound = json.loads(Path('results/repeat_minimax_recovery.json').read_bytes())
    if digest(fit) != bound['outputs_sha256'][str(fit)]:
        raise ValueError('Changed historical weights')
    spec = json.loads(fit.read_bytes())['214']
    checked = {}
    for label, bank in registered.items():
        row = base['sites'][label]
        if (row['methods'] != field(bank['methods'], protocol=214)[0]
                or prior['sites'][label]['bank_sha256'] != base['authorization']['banks'][label]):
            raise ValueError('Changed parent comparison set')
        added = mixtures(row, spec)
        np.testing.assert_allclose(added, extra['sites'][label]['mixtures'], rtol=0, atol=1.e-12)
        rng = np.random.default_rng(20261214217)
        packets = (person(parent, root, key, bank['cli'][key], np.asarray(loss)[:, -1], rng)
                   for key, loss in zip(row['donors'], row['marker_scores'], strict=True))
        new, shuffled = map(np.stack, zip(*packets))
        checked[label] = site(row, saved['sites'][label], added, new, shuffled)
        print(label, 'verified all comparisons', flush=True)
    return dict(**header, score_sha256=digest(scores), sites=checked), table(saved['sites'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'root', 'archive', 'supplement', 'scores', 'audit', 'csv'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report, summary = replay(args.parent, args.root, args.archive, args.supplement, args.scores)
    for path, content in ((args.audit, json.dumps(report, indent=2, allow_nan=False)+'\n'), (args.csv, summary)):
        if not path.exists():
            path.write_text(content)
        elif path.read_text() != content:
            raise ValueError(f'Prior output differs at {path}')
