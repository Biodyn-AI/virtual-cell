"""Recompute the archived benchmark from its sealed forecast and source files."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from organoid_trplet import digest
from organoid_trplet_figures import compare
from organoid_trplet_score import evaluate


def main(studies, source, folder, repo):
    results = repo / 'results'
    receipt = json.loads((results / 'organoid_trplet_seals.json').read_text())
    for name, checksum in receipt['coverage']['source_hashes'].items():
        if digest(source / 'trplet' / name) != checksum:
            raise ValueError(f'Original training data changed: {name}')
    for name, bank in receipt['banks'].items():
        if digest((folder / name).parent / bank['file']) != bank['sha256']:
            raise ValueError(f'Frozen predictions changed: {name}')
    for name, checksum in receipt['artifacts'].items():
        if digest(folder / name) != checksum:
            raise ValueError(f'Saved artifact changed: {name}')
    if digest(folder / 'train.npz') != receipt['coverage']['train_sha256']:
        raise ValueError('Prepared features or training outcomes changed')

    def equal(left, right):
        if isinstance(right, dict):
            if left.keys() != right.keys():
                raise ValueError('Output fields differ')
            for key in right:
                equal(left[key], right[key])
        elif isinstance(right, list):
            if len(left) != len(right):
                raise ValueError('Output axes differ')
            for a, b in zip(left, right):
                equal(a, b)
        elif isinstance(right, (int, float)):
            np.testing.assert_allclose(left, right, rtol=2e-9, atol=2e-11)
        elif left != right:
            raise ValueError(f'Output metadata differs: {left} vs {right}')

    seal = results / 'organoid_fitness_seal.json'
    for name, phase, fixed in [('panel', 'panel', False), ('fixed_panel', 'panel', True),
                               ('all', 'all', False), ('figure', None, False)]:
        expected = json.loads(gzip.decompress((results / f'organoid_trplet_{name}_scores.json.gz').read_bytes()))
        actual = (evaluate(studies, source, folder, phase, seal, full_fixed=fixed)
                  if phase else compare(studies, source, folder))
        equal(actual, expected)
        print(f'Verified {name} scores', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['studies', 'source', 'folder']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.studies, args.source, args.folder, Path(__file__).resolve().parents[1])
