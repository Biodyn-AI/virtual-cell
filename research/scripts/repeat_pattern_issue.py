"""Freeze the joint forecast using only the signed 128-cell reference packet."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from scripts import repeat_pattern_baselines as baselines
from scripts import repeat_pattern_learning as model
from scripts import repeat_pattern_target as target
from scripts.repeat_external_panel import SITES
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_packets import signed, stage
from scripts.repeat_sparse_evaluate import arrays
from scripts.repeat_sparse_issue import read as calibration


INITIAL = [*baselines.METHODS, 'independent', 'factorized', 'direct_pattern', 'recombined', 'pattern']
ADJUSTED = ['matched', 'balanced', 'channel', 'pooled', 'kumo', 'local']


def methods(marginals):
    if not set(ADJUSTED) <= set(marginals) or len(set(marginals)) != len(marginals):
        raise ValueError('Different parent methods')
    return [*INITIAL[:-1], *('product_' + k for k in marginals),
            *('raked_' + k for k in ADJUSTED), 'pattern']


@torch.inference_mode()
def predict(models, teachers, ref, query, cut):
    p = model.marginal(teachers, ref, query, torch.as_tensor(cut)[None])
    heads = [net(ref, query, torch.as_tensor(cut)[None], p) for net in models]

    def mixture(name):
        return target.normalize(torch.stack([v[name][0].softmax(-1) for v in heads]).double().mean(0).numpy())

    def recombine(law):
        return target.product((law @ target.BITS).clip(0, 1))

    joint = mixture('pattern')
    return dict(independent=target.product(p[0].numpy().astype(float)),
                factorized=recombine(mixture('factorized')), direct_pattern=mixture('direct_pattern'),
                recombined=recombine(joint), pattern=joint)


def read(path, sample, source):
    with np.load(path) as archive:
        if (set(archive.files) != {'prob', 'ids', 'names', 'source', 'cut'}
                or archive['source'].item() != source or archive['names'].tolist() != INITIAL
                or not np.array_equal(archive['ids'], sample['ids'])
                or not np.array_equal(archive['cut'], target.thresholds(sample['y']))):
            raise ValueError('Different source, thresholds, query identities or forecasts')
        probs = archive['prob']
    if (probs.dtype != np.float64 or probs.shape != (len(INITIAL), 768, 64)
            or not (probs.min() >= 0 and probs.max() <= 1)
            or not np.allclose(probs.sum(2), 1., atol=1e-10, rtol=0.)):
        raise ValueError('Initial forecasts are invalid')
    return probs


def save(path, sample, cut, probs, source):
    if not path.exists():
        with path.with_suffix('.partial').open('wb') as stream:
            np.savez_compressed(stream, ids=sample['ids'], names=INITIAL, cut=cut, prob=probs, source=source)
        path.with_suffix('.partial').replace(path)
    if not np.array_equal(read(path, sample, source), probs):
        raise ValueError('Cannot reproduce earlier probabilities')


def extend(probs, y, marginal_names, marginal_cdfs):
    """Deterministic products and association adjustments, without access to query outcomes."""
    from scripts import repeat_pattern_dependence as dependence
    cut = target.thresholds(y)
    observed = target.codes(y, cut)
    products = {k: target.from_cdf(f, cut) for k, f in zip(marginal_names, marginal_cdfs, strict=True)}
    raked = [dependence.predict(products[k], observed) for k in ADJUSTED]
    return np.stack([*probs[:-1], *products.values(), *raked, probs[-1]])


def load(folder):
    networks = []
    for mode in model.MODES:
        net = model.Pattern()
        net.load_state_dict(model.checkpoint(folder / (mode + '_pattern.pt'))[0])
        networks.append(net.eval())
    return networks, model.teachers(folder)


def issue(root, parent):
    if ((parent / 'authorized.json').exists() or (parent / 'full/outcomes').exists()
            or (root / 'issued.json').exists()):
        raise ValueError('Require unreleased parent and unsealed predictions')
    design = stage(root, 'design')
    for k in design:
        signed(root, k, design)
    receipt = json.loads(signed(root, 'parent.json', design).read_bytes())
    for name in ('design', 'inputs'):
        if receipt['stages'][name] != json.loads((parent / (name + '.json')).read_bytes()):
            raise ValueError('Different external study')
    inputs = stage(parent, 'inputs')
    nets, teachers = load(root)
    directory = root / 'initial'
    directory.mkdir(exist_ok=True)
    for site in SITES:
        row = json.loads(signed(parent, 'full/' + site + '.json', inputs).read_bytes())
        if row['eligible'] != receipt['attrition'][site]['eligible'] or len(row['donors']) != row['eligible']:
            raise ValueError('Historical selection changed')
        for key in sorted(row['donors']):
            path = signed(parent, 'full/calibration/' + key + '.npz', inputs)
            if row['donors'][key]['calibration_sha256'] != digest(path):
                raise ValueError('Different reference rows')
            sample = calibration(path)
            cut = target.thresholds(sample['y'])
            field = baselines.predict(sample['x'], sample['y'], sample['query'])
            field.update(predict(nets, teachers, *arrays(sample), cut))
            if list(field) != INITIAL:
                raise ValueError('Invalid order of forecasts')
            save(directory / path.name, sample, cut, np.stack(list(field.values())), digest(path))
            print(key, len(field), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('parent', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    issue(args.root, args.parent)
