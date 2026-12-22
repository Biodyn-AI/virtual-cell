"""Measure agreement of phosphorylated ERK and AKT across two deposits from the same study."""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.stats import spearmanr


def run(directory):
    with zipfile.ZipFile(directory / 'PEtab_Kemmer2022.zip') as archive:
        name, = [n for n in archive.namelist() if 'measurementData' in n]
        processed = list(csv.DictReader(io.StringIO(archive.read(name).decode()), delimiter='\t'))
    records = {}
    ligands = dict(EGF='EGF', HRG='NRG1', BTC='BTC', TGF='TGFA')
    for line in ('MCF7', 'T47D'):
        with (directory / f'Data-{line}.csv').open(encoding='latin1') as stream:
            raw = list(csv.DictReader(stream, delimiter=';'))
        by_condition = defaultdict(list)
        for row in raw:
            by_condition[row['Perturbation'], row['Ligand'], int(row['Time'])].append(row)
        records[line] = {}
        antibody_columns = list(raw[0])[11:]
        for marker, column in [('pERK_obs', 'pERK1_pERK2_T202_Y204-CST_4370'), ('pAKT_obs', 'pAKT_T308-CST_9275'),
                               ('pAKT_obs', 'pAKT_S473-CST_9271')]:
            grouped = defaultdict(list)
            keys = defaultdict(list)
            for row in processed:
                if row['observableId'] != marker or '_' + line + '_' not in row['simulationConditionId']:
                    continue
                drug, ligand = row['simulationConditionId'].split('_' + line + '_')
                key = ('none' if drug == 'no_inhibitor' else drug, ligands[ligand], int(float(row['time'])))
                if key[2] < 60:
                    continue
                samples = by_condition[key]
                if len(samples) != 3:
                    raise ValueError('Physical triplicate mismatch for ' + str(key))
                keys[ligand].append(key)
                grouped[ligand].append((np.mean([float(r[column]) for r in samples]), float(row['measurement'])))
            records[line][column] = {}
            for lig, rows in grouped.items():
                x, y = np.array(rows).T
                matches = []
                for antibody in antibody_columns:
                    try:
                        candidates = [np.mean([float(r[antibody]) for r in by_condition[k]]) for k in keys[lig]]
                    except (ValueError, TypeError):
                        continue
                    if np.isfinite(candidates).all() and np.ptp(candidates) > 0:
                        matches.append((float(spearmanr(candidates, y).statistic), antibody))
                records[line][column][lig] = dict(n=len(x), spearman=float(spearmanr(x, y).statistic),
                                                  best_columns=sorted(matches, reverse=True)[:3])
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args.directory), sort_keys=True, allow_nan=False))
