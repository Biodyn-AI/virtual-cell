"""Issue cross-repeat predictions with a separate read path for held measurements."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts.learn1113 import normalize, estimates
from scripts.replicate1118 import occurrences, collapse, symbol_map, paired_ridge
from scripts.response1079 import credit
from scripts.score1114 import (competitors, evaluate, historical, learned, predict, read_locked,
                               without_cellarity)
from scripts.transfer1096 import digest


def paired_table(file, lookup, panel):
    keys, values = [], []
    with gzip.open(file, 'rb') as stream:
        ids = stream.readline().decode().strip().split(';')[1:]
        genes = collapse(ids, lookup)
        for line in stream:
            label, raw = line.split(b';', 1)
            keys.append(label.decode().strip('"'))
            row = np.fromstring(raw, sep=';')
            if len(row) != len(ids):
                raise ValueError('Inconsistent gene columns')
            values.append(row)
    indexes = occurrences(keys)
    counts = np.asarray(values)
    repeated = np.count_nonzero(np.all(counts[indexes[:, 0]] == counts[indexes[:, 1]], axis=1))
    banks = [normalize(counts[use], genes, panel, np.zeros(len(use), int)) for use in indexes.T]
    return np.stack(banks), len(counts), int(repeated)


def prepare(work, reserve):
    folder = work / 'replication'
    registration = json.loads(Path('results/replicate1118_fit.json').read_text())
    reference = folder / 'hgnc_complete_set.txt'
    if digest(reference) != registration['hgnc']['sha256']:
        raise ValueError('Reference mismatch')
    lookup = symbol_map(reference)
    panel = json.loads(Path('results/mask1092_checkpoint.json').read_text())
    sources = json.loads(Path('results/validation1106_sources.json').read_text())
    roster = {}
    for rec in sources['rna']['studies']['GSE199800']['files']:
        name = rec['file']
        line = name.split('_')[2]
        source = reserve / 'rna/GSE199800' / name
        if digest(source) != rec['sha256']:
            raise ValueError('Acquisition mismatch')
        values, count, repeats = paired_table(source, lookup, panel['visible'] + panel['hidden'])
        if values.shape[1] != {'du145': 333, 'lncap': 418}[line]:
            raise ValueError('Repeat count mismatch')
        meta = dict(source=rec['sha256'], rows=count, pairs=values.shape[1], duplicate_pair_rows=repeats)
        for part, matrix in zip(('input', 'held'), np.dsplit(values, 2)):
            path = folder / f'{line}_{part}.npy'
            meta[part + '_genes'] = int(np.isfinite(matrix).all(axis=(0, 1)).sum())
            if meta[part + '_genes'] < 256:
                raise ValueError('Insufficient feature support')
            np.save(path, matrix)
            meta[part] = digest(path)
        roster[line] = meta
    return roster


def combined(methods, weights, same=False):
    return sum(value * methods[key.replace('cross_', 'same_') if same else key]
               for key, value in weights.items())


def issue(work, reserve, prev):
    roster = prepare(work, reserve)
    folder = work / 'replication'
    registration = json.loads(Path('results/replicate1118_fit.json').read_text())
    pair_cov = read_locked(folder / 'paired.npy', registration['model'])
    covs = learned(work / 'dev/covariances.npz')
    fits = historical(prev)
    for line, meta in roster.items():
        visible = read_locked(folder / f'{line}_input.npy', meta['input'])
        for bank, x in enumerate(visible):
            methods = competitors(fits, x)
            methods['no_cellarity'] = predict(without_cellarity(covs), x)
            methods.update(estimates(x, covs, (0.05,)))
            methods.update(paired_ridge(pair_cov, x))
            methods['same_ablation'] = combined(methods, registration['weights'], True)
            methods['repeat'] = combined(methods, registration['weights'])
            path = folder / f'{line}_{bank}_predictions.npz'
            np.savez_compressed(path, **methods)
            meta[f'forecast_{bank}'] = digest(path)
            print(line, bank, len(methods), file=sys.stderr, flush=True)
    return roster


def score(work):
    folder = work / 'replication'
    roster = json.loads(Path('results/replicate1118_issued.json').read_text())
    if set(roster) != {'du145', 'lncap'}:
        raise ValueError('Missing cell line')
    cross, same, extra = {}, {}, {}
    for line, meta in roster.items():
        y = read_locked(folder / f'{line}_held.npy', meta['held'])
        cross[line], same[line] = {}, {}
        extra[line] = dict(mse=np.nanmean((y[0] - y[1])**2),
                           retrieval=np.mean([credit(y[i], y[1-i]) for i in range(2)]))
        for bank in range(2):
            path = folder / f'{line}_{bank}_predictions.npz'
            with read_locked(path, meta[f'forecast_{bank}']) as f:
                methods = {k: f[k] for k in f.files}
            label = f'{line}_{bank}'
            cross[line][label] = y[1-bank], methods
            same[line][label] = y[bank], methods
    return dict(other_repeat=evaluate(cross, 'repeat'), same_repeat=evaluate(same, 'repeat'),
                prior_hidden_measurement=extra)


if __name__ == '__main__':
    phase = {'issue': issue, 'score': score}[sys.argv[1]]
    print(json.dumps(phase(*map(Path, sys.argv[2:])), indent=2, allow_nan=False))
