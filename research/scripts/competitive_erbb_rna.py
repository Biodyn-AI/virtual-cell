"""Forecast and score early MCF7 transcript responses from EGF development arrays."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

DOSES = (.1, .5, 1., 10.)
MINUTES = (5, 10, 15, 30, 45, 60, 90)
NAMED = ('FOS', 'MYC', 'DUSP6')
INPUTS = {'GSE6462': '1c59a9a0b2c4f94202fad5a78ad77c6e3c247df5ada4833a5edfb3f5f48eed46',
          'GSE6521': 'b51e153ca49f92dca382485bd66aae3032a55f081d0674b024a66acb79800fd4',
          'GPL571': '9f5a482f9f3d478b47fc80124600319e569f1e9ab447f3f256d61b1fbacce4fa',
          'GPL570': 'd7cd44352127b1e34f3a720ebea86093ef255a38f1612a85a2962b71bde8f394'}


def read_source(directory, name):
    path = directory / (name + ('_series_matrix.txt.gz' if name.startswith('GSE') else '.annot.gz'))
    if hashlib.sha256(path.read_bytes()).hexdigest() != INPUTS[name]:
        raise ValueError('Unrecognized input ' + name)
    return gzip.open(path, 'rt')


def probes(directory, panel):
    mappings = []
    for platform in ('GPL571', 'GPL570'):
        with read_source(directory, platform) as stream:
            header = next(line for line in stream if line.startswith('ID\t')).rstrip('\n').split('\t')
            mappings.append({r['ID']: r['Gene symbol'] for r in csv.DictReader(stream, delimiter='\t', fieldnames=header)
                             if r.get('Gene symbol') in panel and not r['ID'].endswith('_x_at')})
    return {p: g for p, g in mappings[0].items() if mappings[1].get(p) == g}


def arrays(directory, series, ligand, mapping):
    # Slice columns while parsing. A development run cannot return a held-ligand value.
    with read_source(directory, series) as stream:
        for line in stream:
            if line.startswith('!Sample_title\t'):
                titles = next(csv.reader([line], delimiter='\t'))[1:]
            elif line.startswith('!Sample_geo_accession\t'):
                accessions = next(csv.reader([line], delimiter='\t'))[1:]
            elif line.startswith('!series_matrix_table_begin'):
                break
        control_names = [f'MCF7_dose_control_for_{ligand}'] if series == 'GSE6462' else [
            'MCF7_inhibitor_control_for_U0126', 'MCF7_inhibitor_control_for_AG1478']
        controls = [titles.index(name) for name in control_names]
        live = {}
        for i, title in enumerate(titles):
            match = re.fullmatch('MCF7_dose_' + ligand + r'_(\d+(?:\.\d+)?)nM_(\d+)min', title)
            if match and series == 'GSE6462':
                live[i] = (float(match[1]), int(match[2]))
            match = re.fullmatch('MCF7_inhibitor_HRG_' + r'(\d+)min', title)
            if match and series == 'GSE6521' and ligand == 'HRG':
                live[i] = (10., int(match[1]))
        rows = csv.reader(stream, delimiter='\t')
        if next(rows)[1:] != accessions or not live or len(set(live.values())) != len(live):
            raise ValueError('Ambiguous GEO sample conditions')
        measurements = {}
        for row in rows:
            if row[0] not in mapping:
                continue
            gene = mapping[row[0]]
            denom = np.array([float(row[i + 1]) for i in controls])
            values = np.array([float(row[i + 1]) for i in live])
            if (denom <= 0).any() or (values <= 0).any():
                raise ValueError('Nonpositive GCOS intensity')
            fold = np.log2(values) - np.log2(denom).mean()
            measurements.setdefault(gene, []).append((row[0], fold))
    return list(live.values()), {g: np.median([v for _, v in lab], axis=0) for g, lab in measurements.items()}, {
        g: {p: v.tolist() for p, v in lab} for g, lab in measurements.items() if g in NAMED}, [accessions[i] for i in [*controls, *live]]


def filter_signal(signal):
    """Integrate first-order transcription responses at one-minute intervals."""
    filtered = np.zeros((len(signal), 2))
    retain = np.exp(-1 / np.array([15., 60.]))
    for minute in range(1, len(signal)):
        filtered[minute] = retain * filtered[minute - 1] + (1 - retain) * (signal[minute] + signal[minute - 1]) / 2
    return filtered


def freeze(directory, scratch):
    native = json.loads((scratch / 'rna_activity_MCF7.json').read_text())
    panel = set(native['rna']['10.0']['E'])
    mapping = probes(directory, panel)
    training, obs, _, samples = arrays(directory, 'GSE6462', 'EGF', mapping)
    query = [(d, t) for d in DOSES for t in MINUTES]
    features = {}
    for name in ('native_ERK', 'dose_clock'):
        pairs = {}
        for dose in DOSES:
            for ligand in ('E', 'H'):
                stim = native['erk_delta'][str(dose)][ligand] if name == 'native_ERK' else [0., *([dose / (1 + dose)] * 90)]
                pairs[dose, ligand] = filter_signal(stim)
        x = np.array([pairs[d, 'E'][t] for d, t in training])
        future = np.array([pairs[d, 'H'][t] for d, t in query])
        scale = np.maximum(np.max(np.abs(x), axis=0), 1e-30)
        normalized = x / scale
        features[name] = future / scale @ np.linalg.solve(normalized.T @ normalized + np.eye(2), normalized.T)
    predictions = {}
    for gene, y in obs.items():
        direct, corrected, constant_time = [], [], []
        for dose in DOSES:
            clocks = [t for d, t in training if d == dose]
            source = [v for v, (d, _) in zip(y, training) if d == dose]
            donor = np.interp(MINUTES, [0, *clocks], [0, *source])
            shape = 1 - np.exp(-np.array(clocks) / 30.)
            constant_time.extend((np.dot(shape, source) / np.dot(shape, shape)) * (1 - np.exp(-np.array(MINUTES) / 30.)))
            slopes = native['rna'][str(dose)]
            diff = np.array(slopes['H'][gene])[1:] - np.array(slopes['E'][gene])[1:]
            direct.extend(donor)
            corrected.extend(donor + diff)
        predictions[gene] = dict(zero=[0.] * len(query), EGF_transfer=direct, donor_time_constant=constant_time,
                                 ligand_delta=corrected, native=[native['rna'][str(d)]['H'][gene][native['minutes'].index(t)] for d, t in query])
        predictions[gene].update({k: (m @ y).tolist() for k, m in features.items()})
    return dict(query=query, training_samples=samples, predictions=predictions, sbml=native['sbml_sha256'],
                probes=mapping, development='GSE6462 EGF only')


def score(directory, frozen):
    ledger = json.loads(frozen.read_text())
    output = {}
    queries = [tuple(pair) for pair in ledger['query']]
    for series in ('GSE6462', 'GSE6521'):
        coords, truth, individual, ids = arrays(directory, series, 'HRG', ledger['probes'])
        if set(ids) & set(ledger['training_samples']):
            raise ValueError('Duplicate accession across development and held columns')
        ix = [queries.index(c) for c in coords]
        errors = {g: {m: float(np.mean(np.abs(np.array(curve)[ix] - truth[g]))) for m, curve in forecasts.items()}
                  for g, forecasts in ledger['predictions'].items()}
        methods = sorted(next(iter(errors.values())))
        output[series] = dict(sample_ids=ids, conditions=coords, per_gene=errors, n_genes=len(errors),
                              per_probe_named=individual, measured={g: v.tolist() for g, v in truth.items()},
                              mean_mae={m: float(np.mean([e[m] for e in errors.values()])) for m in methods},
                              named={g: errors[g] for g in NAMED if g in errors})
        print(series, len(errors), sorted((round(v, 4), k) for k, v in output[series]['mean_mae'].items()))
    return dict(studies=output, frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('freeze', 'score'))
    for name in ('directory', 'input', 'output'):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    report = freeze(opts.directory, opts.input) if opts.operation == 'freeze' else score(opts.directory, opts.input)
    opts.output.write_text(json.dumps(report, separators=(',', ':'), sort_keys=True, allow_nan=False))
