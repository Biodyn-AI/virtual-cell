"""Verify Kemmer's fitted observation model against its deposited processed assays."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from competitive_erbb import common_scale
from competitive_erbb_imoto import MINUTES
from competitive_erbb_score import evaluate


CLOCKS = [0, 5, 10, 20, 40, 90]


def one(rows):
    if len(rows) != 1:
        raise ValueError('Expected one processed observation per clock and condition')
    return rows[0]


def run(directory, outputs):
    archive = directory / 'Kemmer/PEtab_Kemmer2022.zip'
    with zipfile.ZipFile(archive) as zf:
        def read_table(prefix):
            name = one([name for name in zf.namelist() if '/' + prefix in name])
            return list(csv.DictReader(io.StringIO(zf.read(name).decode()), delimiter='\t'))
        assays = read_table('measurementData')
        params = {r['parameterId']: float(r['nominalValue']) for r in read_table('parameters_')}
    model = json.loads((directory / 'kemmer_model.json').read_text())['lines']
    scores = {}
    for line in model:
        others = json.loads((outputs / ('competitive_erbb_frozen.json' if line == 'MCF7' else 'competitive_erbb_t47d_frozen.json')).read_text())
        library = (others['profiles']['Kemmer'][line] if line == 'MCF7' else others)['forecasts']
        scores[line] = {}
        for marker, published_marker in [('ERK', 'pERK_obs'), ('AKT_T308', 'pAKT_obs')]:
            actual, predicted, associated = [], [], []
            for ligand in ('EGF', 'HRG'):
                condition = f'no_inhibitor_{line}_{ligand}'
                r = [row for row in assays if row['simulationConditionId'] == condition and row['observableId'] == published_marker]
                trajectory = [one([row for row in r if float(row['time']) == 60 + t]) for t in CLOCKS]
                gain, offset = one(list({row['observableParameters'] for row in trajectory})).split(';')
                gain = params[gain] if gain in params else float(gain)
                offset = params[offset] if offset in params else float(offset)
                kinetic = np.array(model[line][ligand]['ERK' if marker == 'ERK' else 'AKT'])[[MINUTES.index(t) for t in CLOCKS]]
                predicted.append(gain * kinetic + offset)
                actual.append([float(row['measurement']) for row in trajectory])
                associated.append([row['datapointId'] for row in trajectory])
            predicted, actual = np.asarray(predicted), np.asarray(actual)
            if np.any(predicted <= 0) or np.any(actual <= 0):
                raise ValueError('Nonpositive processed assay or projected observation')
            methods = {**library[marker], 'Kemmer_published_assay': common_scale(predicted)}
            errors = evaluate(methods, common_scale(actual))
            log_error = float(np.abs(np.log10(predicted / actual)).mean())
            scores[line][published_marker] = dict(canonical_values=actual.tolist(), canonical_forecast=predicted.tolist(),
                                                   log10_mae=log_error, shape_mae=errors, datapoint_ids=associated)
            print(line, published_marker, 'deposited log10 MAE', round(log_error, 4),
                  sorted((round(np.mean(v), 3), k) for k, v in errors.items())[:5])
    return dict(scores=scores, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), minutes=CLOCKS)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('directory', 'results', 'output'):
        cli.add_argument(k, type=Path)
    opts = cli.parse_args()
    opts.output.write_text(json.dumps(run(opts.directory, opts.results), sort_keys=True, allow_nan=False))
