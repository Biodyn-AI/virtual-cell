"""Compare sealed signaling forecasts with the released blots and independent RPPA replicates."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from competitive_erbb import common_scale
from competitive_erbb_freeze import MARKERS, experimental


FILES = {'MCF7': 'Data-MCF7.csv', 'MDAMB231': 'Data-MDA-MB-231.csv', 'SKBR3': 'Data-SKBR3.csv', 'T47D': 'Data-T47D.csv'}


def raw_replicates(directory, line, times, marker, expected_md5):
    path = directory / FILES[line]
    if hashlib.md5(path.read_bytes()).hexdigest() != expected_md5:
        raise ValueError('Zenodo input checksum mismatch')
    with path.open(encoding='latin1') as handle:
        reader = csv.DictReader(handle, delimiter=';')
        sub = 'T202_Y204' if marker == 'ERK' else 'T308'
        column, = [name for name in reader.fieldnames if sub in name and ('ERK' if marker == 'ERK' else 'AKT') in name]
        observed = {}
        for row in reader:
            if row['Perturbation'] != 'none':
                continue
            key = (row['Ligand'], int(row['Time']), int(row['Replicate']))
            if key in observed:
                raise ValueError('Unexpected duplicate biological replicate')
            observed[key] = float(row[column])
    return np.array([[[observed[('none' if line == 'SKBR3' and t == 0 else lig, 60 + t, rep)]
                       for t in times] for lig in ('EGF', 'NRG1')] for rep in (1, 2, 3)])


def evaluate(forecasts, observed):
    return {method: np.abs(np.asarray(projected)[:, 1:] - observed[:, 1:]).mean(axis=1).tolist()
            for method, projected in forecasts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('scratch', 'frozen', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    root = args.scratch.resolve()
    freeze, output = args.frozen.resolve(), args.output.resolve()
    forecasts = json.loads(freeze.read_text())
    os.chdir(root / 'imoto/python')
    sys.path.insert(0, str(Path.cwd()))
    kemmer = root / 'Kemmer'
    checks = {f['key']: f['checksum'].split(':')[1] for f in json.loads((kemmer / 'zenodo.json').read_text())['files']}
    records, leaderboard = {}, {}
    for study, lines in forecasts['profiles'].items():
        records[study], leaderboard[study] = {}, {}
        for line, cell in lines.items():
            records[study][line] = {}
            for marker, methods in cell['forecasts'].items():
                if study == 'Imoto':
                    observed = common_scale(experimental(line)[marker])
                    additional = {}
                else:
                    raw = raw_replicates(kemmer, line, cell['minutes'], marker, checks[FILES[line]])
                    observed = common_scale(raw.mean(axis=0))
                    alternate = common_scale(np.mean([common_scale(rep) for rep in raw], axis=0))
                    additional = dict(raw_replicates=raw.tolist(), replicate_normalized_mae=evaluate(methods, alternate))
                records[study][line][marker] = dict(observed=observed.tolist(), ligand_mae=evaluate(methods, observed), **additional)
        for marker in MARKERS:
            lines_to_score = lines if study == 'Kemmer' else ('SKBR3',)
            scores = {line: records[study][line][marker]['ligand_mae'] for line in lines_to_score}
            common = set.intersection(*(set(x) for x in scores.values()))
            leaderboard[study][marker] = {method: float(np.mean([np.mean(x[method]) for x in scores.values()])) for method in sorted(common)}
    # Paired bootstrap conditional on these lines and one lab. Replicates and lines,
    # not individual time points, constitute sampling units.
    uncertainty = {}
    rng = np.random.default_rng(92873)
    for marker in MARKERS:
        diffs = []
        for line, endpoints in records['Kemmer'].items():
            raw = np.array(endpoints[marker]['raw_replicates'])
            methods = forecasts['profiles']['Kemmer'][line]['forecasts'][marker]
            ix = rng.integers(0, 3, (2000, 3))
            obs = np.array([common_scale(rep.mean(axis=0)) for rep in raw[ix]])[:, :, 1:]
            errors = [np.abs(np.asarray(methods[m])[:, 1:] - obs).mean(axis=(1, 2)) for m in ('development_blend', 'Imoto_30')]
            diffs.append(errors[0] - errors[1])
        picked = rng.integers(0, len(diffs), (len(diffs), 2000))
        boot = np.array(diffs)[picked, np.arange(2000)].mean(axis=0)
        uncertainty[marker] = np.quantile(boot, [.025, .975]).tolist()
    output.write_text(json.dumps(dict(frozen_sha256=hashlib.sha256(freeze.read_bytes()).hexdigest(), leaderboard=leaderboard,
                                     records=records, interval_blend_minus_Imoto=uncertainty), sort_keys=True, allow_nan=False))
    for study, endpoints in leaderboard.items():
        for marker, scores in endpoints.items():
            print(study, marker, sorted((round(v, 4), k) for k, v in scores.items()))


if __name__ == '__main__':
    main()
