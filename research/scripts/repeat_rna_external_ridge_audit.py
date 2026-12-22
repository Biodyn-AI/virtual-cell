"""Compare the portable physical-plus-ridge forecast with prespecified individual and blended alternatives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compare(errors, labels, index, genes_by_chromosome, seed=20261214):
    """Use shared chromosome draws for every comparison, selecting rivals inside each draw."""
    chrom, groups = np.unique(genes_by_chromosome, return_inverse=True)
    total = np.zeros((len(chrom), len(labels)))
    np.add.at(total, groups, errors)
    weights = np.random.default_rng(seed).multinomial(len(chrom), np.full(len(chrom), 1 / len(chrom)), 8192)
    draws = (weights @ total) / (weights @ np.bincount(groups))[:, None]
    means = errors.mean(0)
    others = np.arange(len(labels)) != index
    winner = np.flatnonzero(others)[np.argmin(means[others])]
    delta = draws[:, others].min(1) - draws[:, index]
    return dict(models=len(labels), rank=1+int(np.sum(means[others] < means[index]-1e-12)), mae=float(means[index]),
                best_rival=str(labels[winner]), best_rival_mae=float(means[winner]),
                gain=float(means[winner]-means[index]), interval=np.quantile(delta, [.025,.975]).tolist())


def evaluate(study, exclude=()):
    manifest = json.loads((study/'issued.json').read_text())
    assert sha(study/'issued.npz') == manifest['bank']
    assert sha(study/'pairs.npz') == manifest['source_checksums']['pairs.npz']
    held = json.loads((study/'held/scores.json').read_text())
    assert sha(study/'held/counts.npz') == held['counts'] and sha(study/'issued.json') == held['issue']
    with np.load(study/'held/counts.npz') as data, np.load(study/'issued.npz') as models, np.load(study/'pairs.npz') as pairs:
        idx = {g:i for i,g in enumerate(data['genes'])}
        rows = [idx[g] for g in models['ids']]
        counts = data['counts'][rows].sum(1)
        keep = (counts[:,1] > 0) & ~np.isin(models['ids'], exclude)
        truth = counts[keep,0] / counts[keep,1]
        chrom = data['chrom'][rows][keep]
        names = models['names'].tolist()
        nomination = names.index('ridge_residual')
        values = models['values'][keep]
        full = np.column_stack([values, pairs['values'][keep]])
        report = {}
        for label,field,methods in [('single',values,names), ('all',full,names+pairs['names'].tolist())]:
            # Numerically identical entries represent the same forecast and cannot win against one another.
            distinct = np.max(np.abs(field-field[:,nomination,None]),axis=0)>1e-12
            distinct[nomination] = True
            mask = np.flatnonzero(distinct)
            report[label] = compare(np.abs(field[:,mask]-truth[:,None]), np.array(methods)[mask], int(np.flatnonzero(mask==nomination)[0]), chrom)
        families = {engine:[j for j,n in enumerate(names) if engine in n] for engine in ('kumo_', 'tabicl/', 'tabdpt/')}
        families['all_pretrained'] = sorted(j for indices in families.values() for j in indices)
        for label,indices in families.items():
            selected = [nomination,*indices]
            report[label.strip('/_')] = compare(np.abs(values[:,selected]-truth[:,None]), np.array(names)[selected], 0, chrom)
        return dict(genes=len(truth), chromosomes=len(np.unique(chrom)), listed_exclusions=list(exclude), competition=report,
                    issue=held['issue'], measurements=held['counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--exclude', nargs='*', default=[])
    options = parser.parse_args()
    options.destination.write_text(json.dumps(evaluate(options.study, options.exclude), indent=2)+'\n')

