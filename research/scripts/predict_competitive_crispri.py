"""Read a sealed transcriptome forecast for a named CRISPRi target and human cell context."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from competitive_crispri import load


ROOT = Path(__file__).resolve().parents[1]


def direct_readout(results, target, values):
    """Use the independently validated direct H1 estimate only for the targeted transcript."""
    if target not in values:
        return None
    seal = results / 'competitive_crispri_own_frozen.json.gz'
    evaluation = load(results / 'competitive_crispri_own_scores.json.gz')
    if hashlib.sha256(seal.read_bytes()).hexdigest() != evaluation['frozen_sha256']:
        raise ValueError('Direct-target forecast differs from the evaluated version')
    calibrated = load(seal)
    entry = calibrated['cases']['H1_2025'].get(target)
    if entry is None:
        return None
    method = calibrated['choice']
    values[target] = entry[method]
    return method


def predict(bank, results, context, target, genes=None, conditioned=False):
    origin = load(results / 'competitive_crispri_genome_frozen.json.gz')
    if target not in origin['targets']:
        raise ValueError(f'{target} is outside the released 300-target panel')
    unit = 'change in ln(1 + counts per 50000)'
    target_order = origin['targets']
    receiving_examples = 0
    if conditioned and context == 'H1_2025':
        record = load(results / 'competitive_crispri_conditioned_frozen.json.gz')
        filename, method = 'conditioned_bank.npz', 'selected_scaled'
        checksum, target_order = record['prediction_sha256'], record['test_order']
        receiving_examples = len(record['train_targets'])
    elif conditioned and context in ('nour', 'feng_genome'):
        record = load(results / 'competitive_crispri_pluripotent_frozen.json.gz')[context]
        filename, method = 'conditioned_' + context + '.npz', record['chosen']
        checksum, target_order = record['bank_sha256'], record['test_ids']
        receiving_examples = record['training']
        unit = 'mean control-standardized expression (z)' if context == 'nour' else 'mean covariate-adjusted expression residual'
    elif conditioned or context in ('nour', 'feng_genome'):
        raise ValueError('The selected context and inference mode do not have a released bank')
    elif context == 'H1_2025':
        method = origin['selected']
        checksum = origin['prediction_sha256'][method]
        filename = 'prediction_' + method + '.npy'
    else:
        external = load(results / 'competitive_crispri_external_frozen.json.gz')
        method = 'fitted_response'
        checksum = external['predictions'][context][method]
        filename = context + '_' + method + '.npy'
    path = bank / filename
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != checksum:
        raise ValueError('Forecast bank checksum differs from the sealed manifest')
    indices = {gene: i for i, gene in enumerate(origin['genes'])}
    if conditioned and context in ('nour', 'feng_genome'):
        eligible = {origin['genes'][i] for i in record['gene_indices']}
    else:
        eligible = set(indices)
    requested = [g for g in indices if g in eligible] if genes is None else genes
    unknown = sorted(set(requested) - eligible)
    if unknown:
        raise ValueError('Unavailable readout genes: ' + ', '.join(unknown))
    if target not in target_order:
        raise ValueError("Target is outside this bank’s held intervention list")
    if conditioned:
        with np.load(path) as profile:
            matrix = profile[method]
    else:
        matrix = np.load(path, mmap_mode='r')
    if matrix.shape != (len(target_order), len(indices)):
        raise ValueError('Forecast bank dimensions differ from the released axes')
    row = matrix[target_order.index(target)]
    coverage = load(results / 'competitive_crispri_genome_coverage.json.gz')
    values = {g: float(row[indices[g]]) for g in requested}
    own_method = direct_readout(results, target, values) if conditioned and context == 'H1_2025' else None
    return dict(context=context, target=target, method=method, direct_target_method=own_method, donor_cells=coverage['source_cells'][target],
                genes_measured_in_any_donor=coverage['measured_genes_any_donor'][target], receiving_training_interventions=receiving_examples, unit=unit,
                values=values)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--bank', type=Path, required=True, help='Directory containing extracted genome prediction arrays')
    cli.add_argument('--results', type=Path, default=ROOT / 'results')
    cli.add_argument('--context', choices=('H1_2025', 'GWCD4i', 'Tian2021_iN', 'nour', 'feng_genome'), default='H1_2025')
    cli.add_argument('--conditioned', action='store_true', help='Use the bank learned from specified receiving training interventions')
    cli.add_argument('--target', required=True)
    cli.add_argument('--gene', action='append', help='Repeat to limit output to named readouts')
    cli.add_argument('--distribution-bank', type=Path, help='Add tested H1 detection and variability readouts')
    args = cli.parse_args()
    profile = predict(args.bank, args.results, args.context, args.target, args.gene, args.conditioned)
    if args.distribution_bank is not None:
        if not args.conditioned or args.context != 'H1_2025':
            cli.error('Distribution readouts require the H1-conditioned forecast')
        from competitive_heterogeneity_readout import read
        profile['single_cell_population'] = read(args.distribution_bank, args.results, args.target, args.gene)
    print(json.dumps(profile, allow_nan=False))
