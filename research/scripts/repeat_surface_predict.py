"""Apply a released panel model to raw calibration and query ADT counts in protocol order."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_network import SurfaceEstimator, GRID


WEIGHTS = ('control', 'noshift', 'shift', 'states0', 'states1', 'weighted3411',
           'capture3411', 'capture3412', 'mixture3411', 'mixture3412', 'binding3411', 'binding3412')


def inputs(sample):
    x, y, query = (np.array(sample[key], dtype='float32') for key in ('x', 'y', 'query'))
    if (x.shape != (128, 20) or y.shape != (128, 7) or query.ndim != 2 or
            query.shape[1] != 20 or not len(query)):
        raise ValueError('Expected paired 128x20 and 128x7 calibration arrays and a nonempty Nx20 query')
    for array in (x, y, query):
        if not (np.isfinite(array).all() and array.min() >= 0 and np.equal(array, np.round(array)).all()):
            raise ValueError('Expected raw nonnegative counts')
    return torch.from_numpy(np.c_[x, y])[None], torch.from_numpy(query)[None]


@torch.inference_mode()
def forecast(model, reference, query):
    return torch.cat([model(reference, block) for block in query.split(256, dim=1)], dim=1)[0].numpy()


def load_weights(root, name):
    if name.startswith(('mixture', 'binding')):
        model = CaptureEstimator(head='mixture')
    else:
        model = CaptureEstimator() if name.startswith('capture') else SurfaceEstimator()
    model.load_state_dict(torch.load(root / (name + '.pt'), weights_only=True, map_location='cpu'))
    return model.eval()


def predict(models, sample):
    reference, query = inputs(sample)
    field = {name: forecast(model, reference, query) for name, model in models.items()}
    field['capture'] = .5 * (field['capture3411'] + field['capture3412'])
    field['states'] = .5 * (field['states0'] + field['states1'])
    field['unified'] = .5 * field['capture'] + .25 * field['weighted3411'] + .25 * field['states']
    field['mixture'] = .5 * (field['mixture3411'] + field['mixture3412'])
    field['joint'] = .5 * (field['mixture'] + field['unified'])
    field['binding'] = .5 * (field['binding3411'] + field['binding3412'])
    field['multi'] = .4 * field['unified'] + .25 * field['mixture'] + .35 * field['binding']
    return field


def panel_distribution(dedicated, external):
    if len(external) != 3 or any(v.shape != dedicated.shape for v in external):
        raise ValueError('Need three aligned external CDFs')
    return .8 * dedicated + .2 * np.mean(external, axis=0)


def issue(models, source, destination, selection=None, public=None):
    with np.load(source) as sample:
        field = predict(models, sample)
        ids = sample['ids'] if 'ids' in sample else np.arange(len(sample['query']))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if public is not None:
        external = []
        for method in ('tabdpt', 'tabicl', 'kumo'):
            with np.load(public / method / source.name) as block:
                np.testing.assert_array_equal(block['ids'], ids)
                if block['source'] != digest:
                    raise ValueError('Public and dedicated input hashes differ')
                external.append(block['cdf'])
        field['public_mean'] = np.mean(external, axis=0)
        field['panel'] = panel_distribution(field['multi'], external)
    if selection:
        field = {selection: field[selection]}
    cdf = np.stack(list(field.values()))
    if len(ids) != cdf.shape[1] or len(set(ids)) != len(ids):
        raise ValueError('Invalid query identifiers')
    if destination.exists():
        raise FileExistsError(destination)
    np.savez_compressed(destination, names=list(field), ids=ids, cdf=cdf, markers=TARGETS,
                        grid=GRID, median=GRID[(cdf < .5).sum(-1)],
                        source=digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--select')
    parser.add_argument('--public', type=Path, help='Root of aligned tabdpt, tabicl and kumo forecasts')
    args = parser.parse_args()
    torch.set_num_threads(2)
    models = {k: load_weights(args.weights, k) for k in WEIGHTS}
    if args.source.is_file():
        issue(models, args.source, args.destination, args.select, args.public)
    else:
        args.destination.mkdir(parents=True, exist_ok=True)
        for path in sorted(args.source.glob('*.npz')):
            issue(models, path, args.destination / path.name, args.select, args.public)
            print(path.stem, flush=True)
