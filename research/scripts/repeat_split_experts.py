"""Recompute 11 forecasts on one 16-cell reference draw per historical participant."""
import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from scripts import repeat_joint_evaluate as joint
from scripts import repeat_short_controls as controls
from scripts import repeat_sparse_evaluate as compact
from scripts.repeat_panel_holdout import digest
from scripts.repeat_pooled_fit import history
from scripts.repeat_pooled_learning import adapted, new_model, sparse
from scripts.repeat_surface_baselines import local_models


EXPERTS = ('stable_joint', 'spectrum_joint', 'margins', 'stable_anchored', 'spectrum_anchored',
           'contextual', 'auxiliary', 'spectrum_direct', 'ridge_cdf_100', 'forest_shared_2', 'marginal')
SIZES = {'Newcastle': 54, 'MGB': 92, 'Chongqing': 40, 'HCC': 15, 'Stanford': 19, 'Berlin': 17}


def load(weights, joint_folder):
    models, hashes = joint.load(weights, joint_folder)
    small, checks = compact.load(weights, benchmarks=False)
    hashes.update({key + '.pt': sha for key, sha in checks.items()})
    context = []
    for mode in compact.MODES:
        path = weights / (mode + '_pooled.pt')
        hashes[path.name] = digest(path)
        if path.with_suffix('.sha256').read_text().split() != [hashes[path.name], path.name]:
            raise ValueError('Different pooled checkpoint')
        net = adapted(new_model())
        net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['pooled'])
        context.append(net.eval())
    return dict(joint=models, compact=small, context=context, hashes=hashes)


@torch.inference_mode()
def predict(state, sample):
    """No other participants or query targets enter any forecast."""
    if set(sample) - {'x', 'y', 'query', 'ids', 'reference_ids'}:
        raise ValueError('Unexpected packet fields')
    controls.validate(sample)
    field = joint.forecasts(state['joint'], sample)
    field.update(compact.predict(state['compact'], sample, references=16))
    ref, query = compact.arrays(sample, references=16)
    field['contextual'] = sum(sparse(net, ref, query)[0].numpy() for net in state['context']) / 2
    for name, cdf in local_models(sample['x'], sample['y'], sample['query']):
        if name in EXPERTS:
            field[name] = cdf
        if name == 'forest_shared_2':
            break
    return controls.checked({key: field[key] for key in EXPERTS}, EXPERTS)


def publish(path, write):
    # Publish only a fully closed payload. A concurrent writer cannot replace an existing file.
    with NamedTemporaryFile(dir=path.parent) as stream:
        write(stream)
        stream.flush()
        os.link(stream.name, path)


def store(path, arrays):
    if path.is_symlink():
        raise ValueError('Unexpected packet link')
    if not path.exists():
        publish(path, lambda stream: np.savez_compressed(stream, **arrays))
    with np.load(path, allow_pickle=False) as old:
        if set(old.files) != set(arrays):
            raise ValueError('Different cached packet')
        for key, array in arrays.items():
            np.testing.assert_array_equal(old[key], array, strict=True)
    return digest(path)


def verify(scores, manifest, report):
    # Study 215 stores marker first. The joint report stores method first.
    path = Path('results/repeat_joint_transfer.json.gz')
    if path.exists():
        with gzip.open(path) as stream:
            extra = json.load(stream)
        if extra['short'] != manifest['short'] or not extra['hashes'].items() <= manifest['hashes'].items():
            raise ValueError('Different joint models or historical reference')
        manifest['joint'] = digest(path)
    for site, row in report['sites'].items():
        donors = manifest['donors'][site]
        if donors != row['donors']:
            raise ValueError('Changed historical participant order')
        actual = np.stack([scores[key] for key in donors])
        for name in EXPERTS[3:]:
            expected = [np.asarray(markers)[:, row['methods'].index(name)] for markers in row['marker_scores']]
            np.testing.assert_allclose(actual[:, EXPERTS.index(name)], expected, atol=1e-7, rtol=0.)
        if manifest['joint'] is not None:
            checked = extra['sites'][site]
            if checked['donors'] != donors or checked['reference_draws'] != 1:
                raise ValueError('Different joint reference selection')
            indices = [extra['methods'].index(name) for name in EXPERTS[:5]]
            expected = np.asarray(checked['marker_losses'])[:, indices]
            np.testing.assert_allclose(actual[:, :5], expected, atol=1e-7, rtol=0.)


def run(short, joint_folder, destination):
    state = load(short / 'weights', joint_folder)
    recent, sha = joint.report_file('short_scores', 'short')
    directory = destination / 'cache'
    directory.mkdir(exist_ok=True, parents=True)
    donors, packets, scores = {}, {}, {}
    manifest = dict(methods=list(EXPERTS), hashes=state['hashes'], donors=donors,
                    packets=packets, short=sha, joint=None)
    for rows, size in ((history(short.parent), 128), (joint.released(short, recent, sha), 16)):
        for site, key, sample, target in rows:
            if (site not in SIZES or key in packets or Path(key).name != key or not key.startswith(site + '-')
                    or len(sample['x']) != size or len(sample['y']) != size or target.shape != (768, 6)
                    or target.dtype.kind not in 'ui' or target.min() < 0):
                raise ValueError('Invalid historical participant or packet')
            # Isolate the same first 16 pairs, even for the four larger reference studies.
            observed = dict(x=sample['x'][:16].copy(), y=sample['y'][:16].copy(), query=sample['query'])
            field = predict(state, observed)
            cdf = np.stack([field[name] for name in EXPERTS])
            if size == 16:
                scores[key] = joint.errors(cdf, target)
            packets[key] = store(directory / (key + '.npz'), dict(**observed, target=target, cdf=cdf))
            donors.setdefault(site, []).append(key)
            print(site, len(donors[site]), flush=True)
    if {s: len(keys) for s, keys in donors.items()} != SIZES or {p.stem for p in directory.glob('*.npz')} != packets.keys():
        raise ValueError('Incorrect cache inventory')
    verify(scores, manifest, recent)
    path = destination / 'cache.json'
    if not path.exists():
        publish(path, lambda stream: stream.write((json.dumps(manifest, indent=2) + '\n').encode()))
    if path.is_symlink() or json.loads(path.read_bytes()) != manifest:
        raise ValueError('Different cache manifest')
    return manifest


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('short', type=Path)
    cli.add_argument('joint_folder', type=Path)
    cli.add_argument('destination', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.short, args.joint_folder, args.destination)
