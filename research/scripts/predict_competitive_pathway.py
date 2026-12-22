"""Forecast human iPSC RNA from the perturbed gene's curated pathway memberships."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from competitive_crispri import load
from competitive_crispri_conditioned import pathways


def normalized(x):
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).reshape(-1))
    return x.multiply(1.0 / np.maximum(1.0e-12, norm)[:, None]).tocsr()


def fit_map(membership, rows, truth, gain, ridge):
    train = normalized(membership[rows])
    gram = (train @ train.T).toarray()
    mean = truth.mean(axis=0)
    center = np.eye(len(rows)) - np.ones((len(rows), len(rows))) / len(rows)
    alpha = np.linalg.solve(center @ gram @ center + ridge * np.eye(len(rows)), center @ (truth - mean))
    return dict(
        rows=np.asarray(rows), kernel_mean=gram.mean(axis=0), alpha=center @ alpha, mean=mean, gain=gain
    )


def project(membership, fit, row):
    train = normalized(membership[fit['rows']])
    query = normalized(membership[[row]])
    similarity = (query @ train.T).toarray()[0]
    return (fit['mean'] + fit['gain'] * ((similarity - fit['kernel_mean']) @ fit['alpha'])).astype(np.float32)


def export(expanded, scratch, reactome, results, output):
    original = load(results / 'competitive_crispri_genome_frozen.json.gz')
    seal = load(results / 'competitive_pathway_frozen.json.gz')
    if seal['selected'] != 'pathway':
        raise ValueError('Selected predictor is not a pathway-only ridge model')
    with np.load(expanded / 'development.npz') as d:
        if d['targets'].tolist() != seal['development']:
            raise ValueError('Training interventions differ')
        genes, truth = d['genes'].tolist(), d['effect'].astype(float)
    feature_genes = original['genes']
    lookup = {g: i for i, g in enumerate(feature_genes)}
    matrix = pathways(reactome, feature_genes)
    rule = seal['choices']['pathway']
    mean = np.nan_to_num(np.nanmean(truth, axis=0))
    truth = np.where(np.isfinite(truth), truth, mean)
    fit = fit_map(
        matrix,
        [lookup[t] for t in seal['development']],
        truth,
        rule['gain'],
        float(rule['rule'].split('_')[1]),
    )
    bank = scratch / 'pathway_bank.npz'
    if hashlib.sha256(bank.read_bytes()).hexdigest() != seal['bank_sha256']:
        raise ValueError('Original bank changed')
    with np.load(bank) as frozen:
        actual = frozen['selected']
    # Verify every pre-test forecast. Use a joint sparse product for this bulk integrity check.
    query = normalized(matrix[[lookup[t] for t in seal['targets']]])
    train = normalized(matrix[fit['rows']])
    predictions = (
        fit['mean'] + fit['gain'] * (((query @ train.T).toarray() - fit['kernel_mean']) @ fit['alpha'])
    ).astype(np.float32)
    maximum = float(np.max(np.abs(predictions - actual)))
    np.testing.assert_allclose(predictions, actual, rtol=2.0e-6, atol=1.0e-7)
    np.savez_compressed(
        output,
        **fit,
        membership_data=matrix.data,
        membership_indices=matrix.indices,
        membership_indptr=matrix.indptr,
        membership_shape=matrix.shape,
        feature_genes=feature_genes,
        genes=genes,
    )
    return dict(
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        covered=int(np.sum(matrix.getnnz(axis=1) > 0)),
        output_genes=len(genes),
        maximum_error_against_registered_bank=maximum,
    )


def predict(bank, results, target, selected):
    metadata = load(results / 'competitive_pathway_portable.json')
    if hashlib.sha256(bank.read_bytes()).hexdigest() != metadata['sha256']:
        raise ValueError('Model digest differs')
    with np.load(bank) as frozen:
        features = frozen['feature_genes'].tolist()
        if target not in features:
            raise ValueError('Intervention is outside the human gene axis')
        row = features.index(target)
        matrix = sparse.csr_matrix(
            (frozen['membership_data'], frozen['membership_indices'], frozen['membership_indptr']),
            shape=tuple(frozen['membership_shape']),
        )
        if not matrix.indptr[row + 1] > matrix.indptr[row]:
            raise ValueError('No eligible pathway annotations for this intervention')
        genes = frozen['genes'].tolist()
        requested = genes if selected is None else selected
        if not set(requested) <= set(genes):
            raise ValueError('Requested output outside fitted panel')
        profile = project(matrix, frozen, row)
        index = {g: i for i, g in enumerate(genes)}
    history = load(results / 'competitive_pathway_frozen.json.gz')
    population = next(
        (k for k in ('development', 'validation', 'targets') if target in history[k]),
        'outside_registered_roster',
    )
    return dict(
        target=target,
        method='Reactome pathway ridge',
        training_interventions=len(history['development']),
        receiving_assay='Feng genome-wide iPSC',
        target_set='test' if population == 'targets' else population,
        units='mean covariate-adjusted expression residual',
        values={g: float(profile[index[g]]) for g in requested},
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    fit = sub.add_parser('export')
    for k in ('expanded', 'scratch', 'reactome', 'results', 'bank'):
        fit.add_argument(k, type=Path)
    query = sub.add_parser('predict')
    for k in ('bank', 'results'):
        query.add_argument(k, type=Path)
    query.add_argument('target')
    query.add_argument('--gene', action='append')
    a = cli.parse_args()
    if a.action == 'export':
        info = export(a.expanded, a.scratch, a.reactome, a.results, a.bank)
        (a.results / 'competitive_pathway_portable.json').write_text(json.dumps(info, sort_keys=True) + '\n')
        print(info)
    else:
        print(json.dumps(predict(a.bank, a.results, a.target, a.gene), allow_nan=False))
