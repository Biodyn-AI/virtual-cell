"""Prepare a fresh 1,000-intervention forecast from independent KOLF and Feng atlases."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_pluripotent_inputs import feng, nour


def register(atlas_targets, atlas_genes, recipient_genes, prior_targets):
    common = set(atlas_genes)
    genes = [gene for gene in recipient_genes if gene in common]
    eligible = set(atlas_targets).intersection(genes).difference(prior_targets)

    def order(gene):
        return hashlib.sha256(('expanded-stem-transfer-01/' + gene).encode()).digest()

    roster = sorted(eligible, key=order)[:1000]
    if len(roster) < 1000 or len(set(genes)) != len(genes):
        raise ValueError('Insufficient unique common perturbations and readouts')
    return dict(
        targets=roster,
        genes=genes,
        splits=dict(development=roster[:600], validation=roster[600:800], test=roster[800:]),
        total_candidates=len(eligible),
    )


def save(path, targets, genes, effect):
    # A missing receiving intervention is absent. Each remaining row preserves its measured-gene mask.
    present = np.isfinite(effect).sum(axis=1) >= 100
    np.savez_compressed(path, targets=np.asarray(targets)[present], genes=genes, effect=effect[present])
    print(path.name, 'interventions', int(present.sum()), 'genes', len(genes), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('development', 'test'))
    for key in ('raw', 'scratch', 'results'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(exist_ok=True, parents=True)
    registration = args.results / 'competitive_expanded_split.json'
    if args.operation == 'development':
        metadata = load(args.raw / 'nour_meta.json')
        original = load(args.results / 'competitive_crispri_genome_frozen.json.gz')
        panel = load(args.results / 'competitive_crispri_pluripotent_frozen.json.gz')['feng_genome'][
            'gene_indices'
        ]
        registry = register(
            metadata['perts'], metadata['genes'], [original['genes'][i] for i in panel], original['targets']
        )
        dump(registration, registry)
        targets, genes = registry['targets'], registry['genes']
        save(args.scratch / 'source.npz', targets, genes, nour(args.raw, targets, genes))
        names = registry['splits']['development'] + registry['splits']['validation']
        observed = feng(args.raw, 'GenomeWideScreen', names, genes)
        cut = len(registry['splits']['development'])
        save(args.scratch / 'development.npz', names[:cut], genes, observed[:cut])
        save(args.scratch / 'validation.npz', names[cut:], genes, observed[cut:])
    else:
        registry = load(registration)
        names, genes = registry['splits']['test'], registry['genes']
        for seal in ('competitive_expanded_frozen.json.gz', 'competitive_expanded_liu_frozen.json.gz'):
            if not (args.results / seal).is_file():
                raise ValueError('Missing forecast registration ' + seal)
        save(args.scratch / 'test.npz', names, genes, feng(args.raw, 'GenomeWideScreen', names, genes))
