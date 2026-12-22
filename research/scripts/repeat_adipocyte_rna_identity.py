"""Check whether matching historical RNA to the correct gene improves the frozen forecast."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from repeat_adipocyte_rna_protein import kinetic


def permute_within_groups(values, groups, rng):
    """Shuffle complete gene assignments inside each prespecified reference-protein stratum."""
    permuted = values.copy()
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        permuted[indices] = rng.permutation(values[indices])
    return permuted


def quintiles(values):
    return np.searchsorted(np.quantile(values, [0.2, 0.4, 0.6, 0.8]), values)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evaluate(study, count):
    receipt = json.loads((study / 'issued.json').read_text())
    source_path = study / 'inputs/Leipzig.npz'
    assert digest(source_path) == receipt['files']['inputs/Leipzig.npz']
    source = read_arrays(source_path)
    order = {gene: row for row, gene in enumerate(source['genes'])}
    spec = json.loads((study / 'reference_parameters.json').read_text())['kinetic']
    source_early = source['protein'][:, 1] - source['protein'][:, 0]
    source_late = source['protein'][:, 2] - source['protein'][:, 0]
    rna = source['rna'][:, 2] - source['rna'][:, 0]
    groups = 5 * quintiles(source_early) + quintiles(source_late)
    observations = read_arrays(study / 'held/native.npz')
    scores = json.loads((study / 'held/scores.json').read_text())
    assert digest(study / 'held/native.npz') == scores['observations']
    rng = np.random.default_rng(126051)
    # Share every assignment across both kinetic terms and all three cell models.
    # This preserves the fitted transfer weight and the marginal donor RNA distribution.
    scenarios = {'assigned': rna[None, :], 'neutral': np.zeros((1, len(rna))),
                 'permuted': np.stack([rng.permutation(rna) for _ in range(count)]),
                 'conditioned': np.stack([permute_within_groups(rna, groups, rng) for _ in range(count)])}
    output = {}
    for cell in ('hAPC', 'TERT-hAPC', 'hWA'):
        receiving = read_arrays(study / 'inputs' / (cell + '.npz'))
        genes = receiving['genes']
        np.testing.assert_array_equal(genes, observations[cell + '_genes'])
        indices = [order[gene] for gene in genes]
        earlier = receiving['protein'][:, 1] - receiving['protein'][:, 0]
        truth = observations[cell + '_day12']
        good = np.isfinite(truth)
        summary = {}
        for label, assignment in scenarios.items():
            historical = kinetic(source_early[indices], assignment[:, indices], 6, **spec)
            target = kinetic(earlier, assignment[:, indices], 6, **spec)
            prediction = target + receipt['gamma'] * (source_late[indices] - historical)
            errors = np.abs(prediction[:, good] - truth[good]).mean(axis=1)
            if label == 'assigned':
                np.testing.assert_allclose(errors[0], scores['panels'][cell + '/full']['single']['mae'], atol=1e-12, rtol=0)
                actual = errors[0]
            summary[label] = {'median': float(np.median(errors)), 'range_95': np.quantile(errors, [.025, .975]).tolist(),
                              'better_than_assigned': int((errors < actual).sum()), 'assignments': len(errors)}
        output[cell] = summary
    return {'post_outcome_diagnostic': True, 'draws': count, 'seed': 126051, 'source_genes': len(rna),
            'stratum_counts': np.bincount(groups, minlength=25).tolist(), 'scores_sha256': digest(study / 'held/scores.json'),
            'cells': output}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.write_text(json.dumps(evaluate(args.study, 500), indent=2, allow_nan=False) + '\n')

