"""Issue pair scores from two unordered measured RNA banks, then check held keys."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.expand1123 import expanded
from scripts.learn1113 import conditional
from scripts.mask1092 import recover
from scripts.replicate1118 import paired_ridge
from scripts.score1114 import learned, read_locked, predict
from scripts.stress1088 import mixture_grid
from scripts.transfer1096 import digest


def banks(x, y, rng):
    if len(x) != len(y):
        raise ValueError('Require a complete one-to-one pairing')
    a, b = rng.permutation(len(x)), rng.permutation(len(y))
    return x[a], y[b], np.argsort(b)[a]


def similarity(estimate, measured, center):
    observed = np.isfinite(measured).all(0)
    if not observed.any() or not np.isfinite(estimate).all():
        raise ValueError('Invalid pair support')

    def transform(profiles):
        x = profiles[:, observed]
        if center:
            x = x - x.mean(0)
        x = x - x.mean(1, keepdims=True)
        return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))
    return transform(estimate) @ transform(measured).T


def assignment(scores):
    return linear_sum_assignment(scores, maximize=True)[1]


def grade(scores, answer):
    match = assignment(scores)
    tied = scores >= scores.max(1, keepdims=True) - 1e-10
    return np.mean(match == answer), np.mean(tied[np.arange(len(answer)), answer] / tied.sum(1))


def pair_scores(x, y, base, full, paired, old):
    """No label, treatment identity, row key or random seed enters this function."""
    h = x.shape[1]
    order = np.r_[h:2*h, :h]
    reverse = {k: v[np.ix_(order, order)] for k, v in full.items()}
    forecasts = {'adapt': predict(base, x), 'expanded': predict(full, x),
                 'cellarity': paired_ridge(paired, x)['same_0.2']}
    for version, (a, b, prior, trained) in old.items():
        historical = recover(a, b, x, prior, trained)
        forecasts[version] = historical['fixed_complete']
        if version == '1105':
            forecasts['ridge'] = historical['ridge']
    forecasts['joint'] = conditional(base['joint'], x)[1]
    reverse_estimate = predict(reverse, y)
    scores = {}
    for center, tag in [(False, 'raw'), (True, 'center')]:
        for label, p in forecasts.items():
            scores[f'{label}_{tag}'] = similarity(p, y, center)
        scores['reverse_' + tag] = similarity(reverse_estimate, x, center).T
    scores['bidirectional'] = np.mean([scores[k + '_center'] for k in
                                      ('expanded', 'cellarity', 'joint', 'reverse')], axis=0)
    return scores


def issue(work, prev):
    roster = json.loads(Path('results/groups1124.json').read_text())
    folder = work / 'recognition'
    rng = np.random.default_rng(1125)
    keys = work / 'keys'
    keys.mkdir(exist_ok=True)
    base = learned(work / 'dev/covariances.npz')
    full = expanded(work, base)
    registered = json.loads(Path('results/replicate1118_fit.json').read_text())
    paired = read_locked(work / 'replication/paired.npy', registered['model'])
    old = {}
    for version, spec in [('1092', 'mask1092_checkpoint'), ('1105', 'export1105_checkpoint')]:
        expected = json.loads(Path('results/' + spec + '.json').read_text())
        with read_locked(prev / f'masked_rna_{version}.npz', expected['sha256']) as f:
            old[version] = f['a'], f['b'], {'complete': f['basis']}, (f['coeff'], f['size'], float(f['scale']))
    for name in sorted(roster):
        rec = roster[name]
        inputs = [read_locked(folder / f'{name}_{part}.npy', rec[part]) for part in ('input', 'held')]
        x, y, key = banks(*inputs, rng)
        if x.shape != y.shape or x.shape != (rec['groups'], 512) or len(x) < 10:
            raise ValueError('Roster mismatch')
        path = keys / f'{name}.npy'
        np.save(path, key)
        rec['key'] = digest(path)
        scores = pair_scores(x, y, base, full, paired, old)
        dest = folder / f'{name}_similarities.npz'
        np.savez_compressed(dest, **scores)
        rec['forecasts'] = digest(dest)
    return roster


def summarize(examples):
    methods = list(next(iter(examples.values()))[2])
    names, weights = mixture_grid(methods, 'bidirectional')
    weights = np.vstack([np.eye(len(methods))[methods.index('bidirectional')], weights])
    raw = names.index('expanded_raw') + 1
    by_site = defaultdict(list)
    by_file = {}
    for name, (site, key, scores) in examples.items():
        stack = np.stack([scores[k] for k in methods])
        performance = np.array([grade(np.einsum('m,mij->ij', w, stack), key) for w in weights])
        by_site[site].append(performance)
        by_file[name] = performance
    means = {site: np.mean(parts, axis=0) for site, parts in by_site.items()}
    total = np.mean(list(means.values()), axis=0)
    shared = total[1:, 0].argmax() + 1

    def summary(perf):
        winner = perf[1:, 0].argmax() + 1
        individual = perf[1:len(methods), 0].argmax() + 1
        return dict(assigned=perf[0, 0], independent=perf[0, 1], controls=len(names),
                    original_independent=perf[raw, 1], original_assigned=perf[raw, 0],
                    best=names[winner-1], best_assigned=perf[winner, 0], shared_assigned=perf[shared, 0],
                    best_single=names[individual-1], best_single_assigned=perf[individual, 0],
                    base={key: row.tolist() for key, row in zip(names[:len(methods)-1], perf[1:len(methods)])})
    wins = sum(m[0, 0] > m[shared, 0] for m in means.values())
    passed = len(means) >= 2 and wins > len(means)/2 and total[0, 0] - total[shared, 0] >= 0.02
    return dict(passed=bool(passed), wins=int(wins), pooled=summary(total),
                programs={k: summary(v) for k, v in means.items()},
                strata={k: summary(v) for k, v in by_file.items()})


def score(work):
    issued = json.loads(Path('results/match1125_issued.json').read_text())
    eligible = json.loads(Path('results/groups1124.json').read_text())
    if set(eligible) != set(issued):
        raise ValueError('Missing stratum')
    examples = {}
    for name, rec in issued.items():
        key = read_locked(work / 'keys' / f'{name}.npy', rec['key'])
        with read_locked(work / 'recognition' / f'{name}_similarities.npz', rec['forecasts']) as f:
            scores = {k: f[k] for k in f.files}
        examples[name] = rec['program'], key, scores
    return summarize(examples)


if __name__ == '__main__':
    phase = {'issue': issue, 'score': score}[sys.argv[1]]
    print(json.dumps(phase(*map(Path, sys.argv[2:])), indent=2, allow_nan=False))
