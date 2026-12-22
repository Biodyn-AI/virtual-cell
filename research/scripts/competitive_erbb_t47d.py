"""Transfer forecasts to the fourth Kemmer cell stock, keeping its assay labels sealed until scoring."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from competitive_erbb import common_scale
from competitive_erbb_freeze import MARKERS, on_clocks
from competitive_erbb_imoto import MINUTES
from competitive_erbb_score import evaluate, raw_replicates

CLOCKS = [0, 5, 10, 20, 40, 90]
DONORS = ('MCF7', 'MDAMB231', 'SKBR3')


def curves(directory, initial, marker, stock):
    native = json.loads((directory / f'native_{stock}.json').read_text())
    return on_clocks([native['doses']['5'][lig][marker] for lig in ('E', 'H')], MINUTES, initial)


def freeze(directory, source_scores):
    earlier = json.loads(source_scores.read_text())['records']['Kemmer']
    specialist = np.mean([json.loads((directory / f'extension/T47D-{i}.json').read_text())['doses']['5']
                          for i in range(1, 31)], axis=0)
    kemmer = json.loads((directory / 'kemmer_model.json').read_text())['lines']['T47D']
    with (directory / 't47d.csv').open() as handle:
        expr = {r['']: r for r in csv.DictReader(handle)}
    stock_names = ['MCF7', 'MDA-MB-231', 'SK-BR-3', 'T47D']
    tpm = np.log1p([[float(expr[g][s]) for g in ('EGFR', 'ERBB2', 'ERBB3', 'ERBB4')] for s in stock_names])
    distance = np.linalg.norm(tpm[:-1] - tpm[-1], axis=1)
    out = {}
    for i, marker in enumerate(MARKERS):
        target = curves(directory, CLOCKS, marker, 'T47D')
        source, source_native, fractional = [], [], []
        for line in DONORS:
            clocks = CLOCKS if line != 'SKBR3' else [0, 5, 20, 90]
            raw = np.asarray(earlier[line][marker]['raw_replicates']).mean(axis=0)
            source.append(on_clocks(raw, clocks, CLOCKS))
            fractional.append(on_clocks(raw / raw[:, :1], clocks, CLOCKS))
            source_native.append(curves(directory, CLOCKS, marker, line))
        mean = np.mean(source, axis=0)
        # Per-ligand multiplicative correction estimated on other full-panel lines.
        numerator = np.sum(np.array(source[:2]) * source_native[:2], axis=(0, 2))
        denominator = np.sum(np.square(source_native[:2]), axis=(0, 2))
        gain = np.clip(numerator / denominator, 0., 4.)
        km = 'ERK' if marker == 'ERK' else 'AKT'
        methods = dict(native_receptors=target, native_reference=curves(directory, CLOCKS, marker, 'reference'),
                       Imoto_30_extension=on_clocks(specialist[:, i], MINUTES, CLOCKS),
                       Kemmer_PEtab_in_sample=on_clocks([kemmer[lig][km] for lig in ('EGF', 'HRG')], MINUTES, CLOCKS),
                       native_residual=common_scale(mean + target - np.mean(source_native, axis=0)),
                       native_ligand_gain=common_scale(gain[:, None] * target), zero=np.zeros_like(mean),
                       donor_mean=common_scale(mean), fractional_donor_mean=common_scale(np.mean(fractional, axis=0)),
                       receptor_neighbours=common_scale(np.average(source, axis=0, weights=(1 + distance) ** -2)))
        methods.update(dict(zip(DONORS, source)))
        out[marker] = {name: value.tolist() for name, value in methods.items()}
    return dict(forecasts=out, minutes=CLOCKS, earlier_scores_sha256=hashlib.sha256(source_scores.read_bytes()).hexdigest())


def score(directory, path):
    sealed = json.loads(path.read_text())
    manifest = json.loads((directory / 'Kemmer/zenodo.json').read_text())['files']
    md5, = [item['checksum'].split(':')[1] for item in manifest if item['key'] == 'Data-T47D.csv']
    records = {}
    for marker, methods in sealed['forecasts'].items():
        raw = raw_replicates(directory / 'Kemmer', 'T47D', CLOCKS, marker, md5)
        mean = raw.mean(axis=0)
        point = evaluate(methods, common_scale(mean))
        records[marker] = dict(raw_replicates=raw.tolist(), ligand_mae=point,
                               fractional_ligand_mae=evaluate(methods, common_scale(mean / mean[:, :1])))
        print(marker, sorted((round(np.mean(v), 4), k) for k, v in point.items()))
    return dict(records=records, freeze_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('freeze', 'score'))
    for name in ('directory', 'input', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    report = freeze(args.directory, args.input) if args.operation == 'freeze' else score(args.directory, args.input)
    args.output.write_text(json.dumps(report, sort_keys=True, allow_nan=False))
