"""Technical checks on same-sample alignment, including a true different-row comparison."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scripts.expand1123 import expanded
from scripts.groups1122 import HGNC, digest, mapping, prepare
from scripts.groups1124 import FILES, count_table, enroll
from scripts.match1125 import assignment, banks, grade, similarity
from scripts.score1114 import learned, predict, read_locked


def split_depth(genes, values, panel):
    index = {k: i for i, k in enumerate(genes)}
    side = np.array([sha256(k.encode()).digest()[0] % 2 for k in genes])
    other = ~np.isin(genes, panel)
    parts = []
    for i, half in enumerate(np.split(np.asarray(panel), 2)):
        depth = 2 * values[:, other & (side == i)].sum(axis=1)
        if depth.min() <= 0:
            raise ValueError('Insufficient depth')
        part = np.full((len(values), len(half)), np.nan)
        for j, name in enumerate(half):
            if name in index:
                raw = values[:, index[name]]
                part[:, j] = np.log2(1 + 1e4 * raw / depth) - np.log2(1 + 1e4 * raw.sum() / depth.sum())
        parts.append(part)
    return parts


def fraction(prediction, truth, rng):
    p, y, answer = banks(prediction, truth, rng)
    sim = similarity(p, y, False)
    first = assignment(sim)
    reversed_columns = assignment(sim[:, ::-1])
    np.testing.assert_equal(first, len(y) - 1 - reversed_columns)
    return float(np.mean(first == answer))


def norm_control(x, y, rng):
    a, b, key = banks(x, y, rng)
    left, right = (np.sqrt(np.nanmean(z**2, axis=1)) for z in (a, b))
    return grade(-(left[:, None] - right[None, :])**2, key)[0]


def check(reserve, work):
    base = expanded(work, learned(work / 'dev/covariances.npz'))
    reference = work / 'replication/hgnc_complete_set.txt'
    if digest(reference) != HGNC:
        raise ValueError('HGNC hash changed')
    spec = json.loads(Path('results/mask1092_checkpoint.json').read_text())
    panel = spec['visible'] + spec['hidden']
    with reference.open() as stream:
        lookup = mapping(((r['symbol'], r['ensembl_gene_id'], r['entrez_id'])
                          for r in csv.DictReader(stream, delimiter='\t')), panel)
    sources = json.loads(Path('results/validation1106_sources.json').read_text())['rna']['studies']
    rng = np.random.default_rng(1126)
    within, repeats = {}, {}
    for name, program, file, n in list(enroll(sources, FILES)):
        source = reserve / 'rna' / program / file['file']
        if digest(source) != file['sha256']:
            raise ValueError('Source file changed')
        genes, values = count_table(source, n, lookup)
        x, y = prepare(genes, values, panel)
        x2, y2 = split_depth(genes, values, panel)
        forecast = predict(base, x)
        shuffled = forecast.copy()
        ok = np.flatnonzero(np.isfinite(y[0]))
        shuffled[:, ok] = forecast[:, rng.permutation(ok)]
        within[name] = dict(program=program, profiles=n, original=fraction(forecast, y, rng),
                            separate_depth=fraction(predict(base, x2), y2, rng),
                            norm_only=norm_control(x, y, rng), shuffled_genes=fraction(shuffled, y, rng))
    folder = work / 'replication'
    for line, meta in json.loads(Path('results/replicate1118_issued.json').read_text()).items():
        y = read_locked(folder / f'{line}_held.npy', meta['held'])
        metrics = []
        for bank in range(2):
            with read_locked(folder / f'{line}_{bank}_predictions.npz', meta[f'forecast_{bank}']) as f:
                p = f['adapt_0.05']
            metrics.append([fraction(p, y[bank], rng), fraction(p, y[1-bank], rng)])
        same, other = np.mean(metrics, axis=0)
        repeats[line] = dict(profiles=len(y[0]), same=same, other=other)
    return dict(within=within, repeats=repeats)


if __name__ == '__main__':
    print(json.dumps(check(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
