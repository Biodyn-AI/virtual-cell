"""Export and apply the validated KOLF-to-Feng gene expression transfer function."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from competitive_crispri import load
from competitive_expanded import coefficients, partition
from competitive_pluripotent_inputs import nour


def apply(parameters, source):
    mean = parameters['receiving_mean']
    # Match the staged fit's arithmetic before converting its final bank to float32.
    base = mean + (source - parameters['source_mean']) * parameters['slope']
    return (mean + parameters['gain'] * (base - mean)).astype(np.float32)


def export(scratch, results, destination):
    reg = load(results / 'competitive_expanded_split.json')
    frozen = load(results / 'competitive_expanded_frozen.json.gz')
    method = frozen['selected']
    if not method.startswith('gene_slopes_') or '_plus_' in method:
        raise ValueError('The sealed model requires a different parameter representation')
    selected_genes = frozen['gene_indices']
    names, source = partition(scratch / 'source.npz', reg, reg['targets'])
    tr, truth = partition(scratch / 'development.npz', reg, frozen['development'])
    if tr != frozen['development'] or names != reg['targets']:
        raise ValueError('Training order differs from the evaluated fit')
    positions = {g: i for i, g in enumerate(names)}
    source = source[:, selected_genes]
    truth = truth[:, selected_genes]
    x = source[[positions[t] for t in tr]]
    params = dict(
        slope=coefficients(x, truth, float(method.split('_')[-1])),
        source_mean=x.mean(axis=0),
        receiving_mean=truth.mean(axis=0),
        gain=frozen['choices'][method]['gain'],
    )
    bank = scratch / 'expanded_bank.npz'
    if hashlib.sha256(bank.read_bytes()).hexdigest() != frozen['bank_sha256']:
        raise ValueError('Expected the pre-test forecast bank')
    predicted = apply(params, source[[positions[t] for t in frozen['test']]])
    with np.load(bank) as original:
        np.testing.assert_array_equal(predicted, original['selected'][:, selected_genes])
    np.savez_compressed(
        destination,
        **params,
        method=method,
        genes=np.asarray(reg['genes'])[selected_genes],
        original_bank_sha256=frozen['bank_sha256'],
    )
    print(
        'Export reproduced all 200 sealed predictions. SHA256',
        hashlib.sha256(destination.read_bytes()).hexdigest(),
    )


def forecast(model, atlas, target, requested, results):
    meta = load(atlas / 'nour_meta.json')
    if meta['perts'].count(target) != 1:
        raise ValueError(f'{target} lacks a uniquely mapped KOLF perturbation')
    reg = load(results / 'competitive_expanded_split.json')
    model_sha = (results / 'competitive_expanded_portable_sha256.txt').read_text().strip()
    if hashlib.sha256(model.read_bytes()).hexdigest() != model_sha:
        raise ValueError('Parameters differ from the verified release')
    with np.load(model) as fit:
        genes = fit['genes'].tolist()
        selected = genes if requested is None else requested
        positions = {g: i for i, g in enumerate(genes)}
        if any(g not in positions for g in selected):
            raise ValueError('Requested gene is outside the fitted receiving panel')
        source = nour(atlas, [target], genes)[0]
        if not np.isfinite(source).all():
            raise ValueError('A required source gene is missing')
        estimate = apply(fit, source)
        method = fit['method'].item()
    provenance = next((k for k, v in reg['splits'].items() if target in v), 'outside_evaluation_roster')
    return dict(
        source='KOLF2.1J',
        receiver='Feng genome-wide iPSC assay',
        target=target,
        method=method,
        target_split=provenance,
        unit='mean covariate-adjusted expression residual',
        values={g: float(estimate[positions[g]]) for g in selected},
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='operation', required=True)
    pack = sub.add_parser('export')
    for key in ('scratch', 'results', 'output'):
        pack.add_argument(key, type=Path)
    query = sub.add_parser('predict')
    for key in ('model', 'atlas', 'results'):
        query.add_argument(key, type=Path)
    query.add_argument('target')
    query.add_argument('--gene', action='append')
    args = cli.parse_args()
    if args.operation == 'export':
        export(args.scratch, args.results, args.output)
    else:
        print(
            json.dumps(
                forecast(args.model, args.atlas, args.target, args.gene, args.results), allow_nan=False
            )
        )
