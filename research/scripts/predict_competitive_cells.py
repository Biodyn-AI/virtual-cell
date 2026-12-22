"""Predict a user-specified H1 cell population from a frozen joint RNA mean and training controls."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from competitive_crispri import load
from competitive_de_rank_joint_predict import predict as joint_predict
from competitive_luan_de import OriginalCounts
from competitive_population_joint import materialize


CONTROL_CELLS = 38176


def configuration(target, cells, training, validation, test, kolf):
    if not 1 <= cells <= CONTROL_CELLS:
        raise ValueError(f'--cells must be between 1 and {CONTROL_CELLS} for sampling without replacement')
    if target in training:
        raise ValueError(f'{target} contributed H1 responses to the fixed training fit')
    if target in validation:
        return 'validation'
    if target in test:
        return 'test'
    if kolf.count(target) != 1:
        raise ValueError(f'{target} has no uniquely mapped public KOLF intervention profile')
    return 'prospective'


def generate(package, ranges, target, cells, requested, output):
    package, ranges, output = Path(package), Path(ranges), Path(output)
    fixed = package / 'derived'
    with np.load(fixed / 'inference.npz', allow_pickle=False) as model:
        genes, training = model['genes'].tolist(), model['train_targets'].tolist()
    if requested is not None:
        missing = sorted(set(requested) - set(genes))
        if missing:
            raise ValueError('Unavailable H1 RNA readouts: ' + ', '.join(missing))
        if len(set(requested)) != len(requested):
            raise ValueError('Provide each requested H1 readout once')
    kolf = load(package / 'raw/nour_meta.json')['perts']
    # These two NPZ entries contain identity names only. Never read historical target cell counts.
    with np.load(fixed / 'centered-means.npz', allow_pickle=False) as bank:
        scope = configuration(target, cells, training, bank['validation_targets'], bank['test_targets'], kolf)
    with TemporaryDirectory(dir=output.parent) as staging:
        mean_file = Path(staging) / 'mean.json.gz'
        joint_predict(package, [target], None, mean_file)
        prediction = load(mean_file)
        if prediction['selected'] != 'signed25' or prediction['genes'] != genes:
            raise ValueError('Unexpected joint model or gene order')
        record = prediction['targets'][target]
        means = np.asarray(record['mean_single_cell_log'], dtype=np.float32)
        if means.shape != (len(genes),) or not np.isfinite(means).all() or np.any(means < 0):
            raise ValueError('The joint model did not return a valid nonnegative H1 expression profile')
        controls = OriginalCounts(ranges, 'train', [], genes)
        if len(controls.labels) != CONTROL_CELLS:
            raise ValueError('Unexpected H1 training control pool')
        result = materialize(controls, genes, target, scope, cells, means, requested)
        result.update(mean_source=record['source'], kolf_available=kolf.count(target) == 1,
                      mean_model=prediction['selected'], unit=prediction['unit'], cell_count_source='user')
        created = Path(staging) / 'cells.npz'
        np.savez_compressed(created, **result)
        created.replace(output)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package', type=Path, help='Released competitive-de-rank mean model archive')
    cli.add_argument('ranges', type=Path, help='Original H1 training HDF5 range archive')
    cli.add_argument('output', type=Path, help='Destination NPZ with cells as rows')
    cli.add_argument('--target', required=True)
    cli.add_argument('--cells', required=True, type=int, help='Number of distinct control templates to sample')
    cli.add_argument('--gene', action='append', help='Optional output RNA; repeat to choose its order')
    a = cli.parse_args()
    generate(a.package, a.ranges, a.target, a.cells, a.gene, a.output)
