"""Forecast an independent SKBR3 acquisition in log2 fold-change units."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from competitive_erbb_freeze import MARKERS
from competitive_erbb_imoto import MINUTES


TIMES = [0, 10, 20, 60, 120]
SOURCE_TIMES = [0, 5, 20, 90]


def fit_amplitude(curve, target, noise=0.):
    x, y = np.asarray(curve)[1:], np.asarray(target)[1:]
    return max(0., float(x @ y / (x @ x + noise))) if x @ x + noise > 0 else 0.


def freeze(directory, source_scores):
    donor = json.loads(source_scores.read_text())['records']['Kemmer']
    native = json.loads((directory / 'native_SKBR3.json').read_text())['doses']['5']['E']
    published = np.mean([json.loads((directory / f'members/SKBR3-{i}.json').read_text())['doses']['5'][0]
                         for i in range(1, 31)], axis=0)
    forecasts = {}
    for i, marker in enumerate(MARKERS):
        raw = np.asarray(donor['SKBR3'][marker]['raw_replicates'])[:, 0]
        folds = np.log2(raw / raw[:, :1])
        source = folds.mean(axis=0)
        mcf = np.asarray(donor['MCF7'][marker]['raw_replicates'])[:, 0]
        transfer = np.mean(np.log2(mcf / mcf[:, :1]), axis=0)
        curves = dict(zero=np.zeros(len(TIMES)), prior_SKBR3=np.interp(TIMES, SOURCE_TIMES, source),
                      other_stock=np.interp(TIMES, [0, 5, 10, 20, 40, 90], transfer))
        for name, array in [('native', native[marker]), ('Imoto', published[i]), ('step', [0, *([1.] * (len(MINUTES) - 1))])]:
            delta = np.asarray(array) - array[0]
            divisor = np.max(np.abs(delta))
            if divisor <= 0:
                raise ValueError('No dynamic range in simulation')
            trajectory = delta / divisor
            early = np.interp(SOURCE_TIMES, MINUTES, trajectory)
            late = np.interp(TIMES, MINUTES, trajectory)
            curves[name] = fit_amplitude(early, source) * late
            if name == 'native':
                # Penalize uncertain gain using donor replicate variance on the same scale as its mean response.
                noise = folds[:, 1:].var(axis=0, ddof=1).sum() / (len(raw) * max(source[1:] @ source[1:], 1e-10))
                curves['native_shrunk'] = fit_amplitude(early, source, noise) * late
        forecasts[marker] = {k: v.tolist() for k, v in curves.items()}
    return dict(minutes=TIMES, forecasts=forecasts, source_sha256=hashlib.sha256(source_scores.read_bytes()).hexdigest())


def score(directory, frozen):
    source = directory / 'Kemmer/Data-SKBR3-B.csv'
    manifest = json.loads((source.parent / 'zenodo.json').read_text())['files']
    entry, = [item for item in manifest if item['key'] == source.name]
    if entry['checksum'] != 'md5:' + hashlib.md5(source.read_bytes()).hexdigest():
        raise ValueError('Receiving acquisition checksum differs')
    sealed = json.loads(frozen.read_text())
    with source.open(encoding='latin1') as stream:
        rows = list(csv.DictReader(stream, delimiter=';'))
    records = {}
    for marker, column in zip(MARKERS, ('pERK1_pERK2_T202_Y204', 'pAKT_T308')):
        raw = []
        for rep in (1, 2, 3):
            series = []
            for t in TIMES:
                spots = [r for r in rows if r['Perturbation'] == 'no_inhibitor' and r['Ligand'] == 'EGF' and
                         int(r['Time']) == 60 + t and int(r['Replicate']) == rep]
                if len(spots) != 3 or len({r['SampleID'] for r in spots}) != 1:
                    raise ValueError('Unexpected physical sample or spot replication')
                series.append(np.mean([float(r[column]) for r in spots]))
            raw.append(series)
        raw = np.asarray(raw)
        obs = np.log2(raw / raw[:, :1]).mean(axis=0)
        errors = {k: float(np.mean(np.abs(np.asarray(v)[1:] - obs[1:]))) for k, v in sealed['forecasts'][marker].items()}
        records[marker] = dict(log2_fold=obs.tolist(), raw_biological_replicates=raw.tolist(), mae=errors)
        print(marker, sorted((round(v, 4), k) for k, v in errors.items()))
    return dict(records=records, frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('freeze', 'score'))
    for k in ('directory', 'input', 'output'):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    report = freeze(args.directory, args.input) if args.operation == 'freeze' else score(args.directory, args.input)
    args.output.write_text(json.dumps(report, sort_keys=True, allow_nan=False))
