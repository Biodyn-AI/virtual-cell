"""Apply the frozen six-marker pattern predictor to one participant offline."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_pattern_issue as issue
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_keys import INPUTS, TARGETS


WEIGHTS = {
    'stable_channel.pt': '38ee1d357f617caba6d9d11576351e475d795e2aa0b9d6477529f13c216fbba5',
    'spectrum_channel.pt': '709332466e9b879a90ff2eca1bb3d8e956817d00e11e8bdea568593dd1b563d5',
    'stable_pattern.pt': '7348f494328eae83be85d2f8c1b687515d827155028e61de1af7adb3957ce06e',
    'spectrum_pattern.pt': 'c229f6e78b4c0482acc6e25a4736e9972d92585cf45f6f467e2f3dd78214ab97',
}


def load(folder):
    for name, checksum in WEIGHTS.items():
        if digest(folder / name) != checksum:
            raise ValueError('Different trained weights for ' + name)
    return issue.load(folder)


def read(source):
    with np.load(source, allow_pickle=False) as archive:
        if (set(archive.files) != {'x', 'y', 'query', 'ids', 'reference_ids', 'inputs', 'markers'}
                or archive['inputs'].tolist() != list(INPUTS) or archive['markers'].tolist() != list(TARGETS)):
            raise ValueError('Require the named seven inputs and six targets in the registered order')
        sample = {k: archive[k] for k in ('x', 'y', 'query', 'ids', 'reference_ids')}
    ids, refs = sample['ids'], sample['reference_ids']
    if (ids.shape != (768,) or refs.shape != (128,) or ids.dtype.kind not in 'iuU'
            or refs.dtype.kind not in 'iuU' or (ids.dtype.kind == 'U') != (refs.dtype.kind == 'U')
            or len(set(ids) | set(refs)) != 896
            or any(t.dtype.kind == 'U' and (np.char.strip(t) == '').any() for t in (ids, refs))):
        raise ValueError('Require 768 distinct query and 128 separate reference IDs')
    if (sample['query'].shape != (768, 7) or sample['x'].shape != (128, 7)
            or not sample['query'].any(1).all() or not sample['x'].any(1).all()):
        raise ValueError('Expected positive visible totals for each cell')
    ref, query = issue.arrays(sample)
    return ref, query, issue.target.thresholds(sample['y']), ids


def predict(state, source, destination):
    ref, query, cut, ids = read(source)
    law = issue.predict(*state, ref, query, cut)['pattern']
    bits = issue.target.BITS.astype(np.uint8)
    with destination.open('xb') as stream:
        np.savez_compressed(stream, ids=ids, probability=law, most_likely=law.argmax(1),
                            above=law @ bits, bits=bits, cut=cut, inputs=INPUTS, markers=TARGETS,
                            source=digest(source))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('weights', type=Path)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    predict(load(args.weights), args.source, args.output)
