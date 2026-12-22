"""Add study-level covariance estimates without fitting to bulk test arrays."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from scripts.apply1118 import combined
from scripts.learn1113 import correlation_prior, estimates
from scripts.replicate1118 import paired_ridge
from scripts.score1114 import (competitors, evaluate, historical, learned, predict, read_locked,
                               without_cellarity)
from scripts.transfer1096 import digest


def augment(base, programs):
    if set(base).intersection(programs):
        raise ValueError('Covariance name collision')
    out = dict(base)
    identity = np.eye(len(base['latent']))
    components = [base['new_assay'] - identity]
    for key, strata in programs.items():
        cov = np.mean([correlation_prior(values) for values in strata], axis=0)
        components.append(cov)
        out[key] = cov + identity
    out['pooled_new'] = np.mean(components, axis=0) + 0.5 * identity
    return out


def train(work):
    base = learned(work / 'dev/covariances.npz')
    programs = defaultdict(list)
    for name, rec in json.loads(Path('results/groups1114.json').read_text()).items():
        profiles = [read_locked(work / 'rna' / f'{name}_{part}.npy', rec[part]) for part in ('input', 'held')]
        programs[rec['program']].append(np.column_stack(profiles))
    for name, rec in json.loads(Path('results/replicate1118_issued.json').read_text()).items():
        profiles = [read_locked(work / 'replication' / f'{name}_{part}.npy', rec[part]) for part in ('input', 'held')]
        programs['GSE199800'].extend(np.concatenate(profiles, axis=2))
    if len(programs) != 4:
        raise ValueError('Unexpected training roster')
    covs = augment(base, programs)
    dest = work / 'dev/expanded.npz'
    np.savez_compressed(dest, **{k: v for k, v in covs.items() if k not in base})
    return dict(model=digest(dest), profiles={k: [len(a) for a in v] for k, v in programs.items()})


def expanded(work, base):
    fit = json.loads(Path('results/expand1123_fit.json').read_text())
    with read_locked(work / 'dev/expanded.npz', fit['model']) as f:
        return {**base, **{k: f[k] for k in f.files}}


def issue(work, prev):
    roster = json.loads(Path('results/groups1122.json').read_text())
    if not roster or {r['program'] for r in roster.values()} - {'GSE220051', 'GSE314310', 'GSE276310'}:
        raise ValueError('Unexpected test programs')
    base = learned(work / 'dev/covariances.npz')
    extra = expanded(work, base)
    registered = json.loads(Path('results/replicate1118_fit.json').read_text())
    paired = read_locked(work / 'replication/paired.npy', registered['model'])
    fits = historical(prev)
    for name, rec in roster.items():
        x = read_locked(work / 'bulk' / f'{name}_input.npy', rec['input'])
        if x.shape != (rec['groups'], 512) or len(x) < 10 or min(rec['coverage']) < 256:
            raise ValueError('Invalid test panel')
        methods = competitors(fits, x)
        methods['no_cellarity'] = predict(without_cellarity(base), x)
        methods.update(estimates(x, base, (0.05,)))
        methods.update(paired_ridge(paired, x))
        methods['same_ablation'] = combined(methods, registered['weights'], True)
        methods['repeat'] = combined(methods, registered['weights'])
        new = estimates(x, extra, (0.05,))
        methods.update({k: new[k] for k in extra if k not in base})
        methods['expanded'] = new['adapt_0.05']
        dest = work / 'bulk' / f'{name}_predictions.npz'
        np.savez_compressed(dest, **methods)
        rec.update(forecasts=digest(dest), entries=len(methods))
        print(name, len(x), len(methods), file=sys.stderr, flush=True)
    return roster


def score(work):
    issued = json.loads(Path('results/expand1123_issued.json').read_text())
    original = json.loads(Path('results/groups1122.json').read_text())
    if set(issued) != set(original):
        raise ValueError('Incomplete test roster')
    blocks = defaultdict(dict)
    for name, rec in issued.items():
        y = read_locked(work / 'bulk' / f'{name}_held.npy', original[name]['held'])
        with read_locked(work / 'bulk' / f'{name}_predictions.npz', rec['forecasts']) as f:
            models = {k: f[k] for k in f.files}
        blocks[rec['program']][name] = y, models
    return evaluate(blocks, 'expanded')


if __name__ == '__main__':
    phase = {'train': train, 'issue': issue, 'score': score}[sys.argv[1]]
    print(json.dumps(phase(*map(Path, sys.argv[2:])), indent=2, allow_nan=False))
