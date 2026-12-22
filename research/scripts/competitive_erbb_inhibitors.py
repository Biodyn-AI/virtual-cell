"""Evaluate matched-time HRG responses in the presence of MEK or EGFR inhibition."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from competitive_erbb_rna import MINUTES, NAMED, arrays, filter_signal, read_source


RETENTION = {'U0126': .25, 'AG1478': .1}


def freeze(scratch, previous):
    perturb = json.loads((scratch / 'native_inhibitors.json').read_text())['conditions']
    activity = json.loads((scratch / 'rna_activity_MCF7.json').read_text())
    source = json.loads((previous / 'competitive_erbb_rna_frozen.json').read_text())
    observed_hrg = json.loads((previous / 'competitive_erbb_rna_scores.json').read_text())['studies']['GSE6521']
    if observed_hrg['conditions'] != [[10., t] for t in MINUTES]:
        raise ValueError('Unexpected HRG-only dose or clocks')
    train, donor, _, _ = arrays(scratch / 'Saeki', 'GSE6462', 'EGF', source['probes'])
    x = np.array([filter_signal(activity['erk_delta'][str(d)]['E'])[t] for d, t in train])
    scale = np.max(np.abs(x), axis=0)
    x = x / scale
    ridge = np.linalg.solve(x.T @ x + np.eye(2), x.T)
    forecasts = {}
    for drug, nominal in RETENTION.items():
        projections = {}
        arms = perturb[drug]
        full = filter_signal(arms['1.0']['erk_delta'])[list(MINUTES)]
        for retention in (nominal, .01, .5):
            arm = arms[str(retention)]
            filtered = filter_signal(arm['erk_delta'])[list(MINUTES)]
            diff = (filtered - full) / scale @ ridge
            for gene, measured in observed_hrg['measured'].items():
                observed = np.array(measured)
                if gene not in projections:
                    projections[gene] = dict(zero=np.zeros_like(observed).tolist(), HRG_alone=measured,
                                             half_response=(.5 * observed).tolist(), nominal_fraction=(nominal * observed).tolist())
                name = 'nominal' if retention == nominal else str(retention)
                projections[gene]['native_' + name] = arm['rna'][gene]
                projections[gene]['ERK_correction_' + name] = (observed + diff @ donor[gene]).tolist()
                projections[gene]['native_correction_' + name] = (
                    observed + np.asarray(arm['rna'][gene]) - arms['1.0']['rna'][gene]).tolist()
        forecasts[drug] = projections
    return dict(forecasts=forecasts, minutes=MINUTES, probes=source['probes'], retained_kinase_activity=RETENTION,
                simulation_sha256=hashlib.sha256((scratch / 'native_inhibitors.json').read_bytes()).hexdigest())


def score(scratch, path):
    sealed = json.loads(path.read_text())
    mapping = sealed['probes']
    with read_source(scratch / 'Saeki', 'GSE6521') as stream:
        for line in stream:
            if line.startswith('!Sample_title\t'):
                titles = next(csv.reader([line], delimiter='\t'))[1:]
            if line.startswith('!series_matrix_table_begin'):
                break
        reader = csv.reader(stream, delimiter='\t')
        next(reader)
        pairs = {}
        for d in RETENTION:
            pairs[d] = [(titles.index(f'MCF7_inhibitor_{d}_{t}min') + 1,
                         titles.index(f'MCF7_inhibitor_HRG_{d}_{t}min') + 1) for t in MINUTES]
        obs = {d: {} for d in RETENTION}
        for row in reader:
            if row[0] not in mapping:
                continue
            for d in pairs:
                y = np.array([float(row[j]) / float(row[i]) for i, j in pairs[d]])
                if not np.isfinite(y).all() or y.min() <= 0:
                    raise ValueError('Invalid combination or matching monotherapy intensity')
                obs[d].setdefault(mapping[row[0]], []).append(np.log2(y))
    records = {}
    for drug, genes in sealed['forecasts'].items():
        measured = {g: np.median(values, axis=0) for g, values in obs[drug].items()}
        errors = {g: {m: float(np.abs(np.array(p) - measured[g]).mean()) for m, p in methods.items()} for g, methods in genes.items()}
        average = {k: float(np.mean([m[k] for m in errors.values()])) for k in next(iter(errors.values()))}
        records[drug] = dict(measured={g: x.tolist() for g, x in measured.items()}, per_gene=errors, mean_mae=average,
                             named={g: errors[g] for g in NAMED})
        print(drug, sorted((round(v, 4), k) for k, v in average.items()))
    return dict(frozen_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), records=records)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('freeze', 'score'))
    for name in ('scratch', 'input', 'output'):
        cli.add_argument(name, type=Path)
    opts = cli.parse_args()
    report = freeze(opts.scratch, opts.input) if opts.operation == 'freeze' else score(opts.scratch, opts.input)
    opts.output.write_text(json.dumps(report, sort_keys=True, separators=(',', ':'), allow_nan=False))
