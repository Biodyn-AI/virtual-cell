"""Fit family 209 on old measurements and issue its three distributions without query labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_confirmation import SITES, roster
from scripts.repeat_surface_depth_calibration import calibrated, columns, fit
from scripts.repeat_surface_depth_scores import ADDITIONS, DEPTH, bank
from scripts.repeat_surface_fusion import moments
from scripts.repeat_surface_fusion_cache import SITES as HISTORICAL
from scripts.repeat_surface_fusion_lean import REQUIRED
from scripts.repeat_surface_predict import forecast, inputs


def pooled(matrices):
    if set(matrices) != set(HISTORICAL):
        raise ValueError('Expected only the two historical laboratories')
    return np.mean([np.mean(matrices[site], axis=0) for site in HISTORICAL], axis=0)


def load_model(weights, excluded='none'):
    net = CaptureEstimator(head='mixture')
    state = torch.load(weights/f'depth_{excluded}.pt', weights_only=True, map_location='cpu')
    net.load_state_dict(state)
    return net.eval()


def predictions(field, query, spec):
    return np.stack([field['adapted'], calibrated(field, query, spec['shared_only']),
                     calibrated(field, query, spec[DEPTH])])


def fit_development(fusion, weights, output):
    stats = {}
    seen = []
    for site in HISTORICAL:
        model = load_model(weights, site)
        with np.load(fusion/f'{site}.npz') as lab:
            names = lab['names'].tolist()
            donors = lab['donors'].tolist()
        assert len(donors) == {'FredHutch': 11, 'Novartis': 16}[site]
        stats[site] = []
        for donor in donors:
            assert donor.startswith(site+'-') and donor not in seen
            seen.append(donor)
            block = np.load(fusion/f'{donor}.npy', mmap_mode='r')
            field = {k: block[names.index(k)] for k in REQUIRED}
            with np.load(fusion/f'{donor}.npz') as sample:
                field['adapted'] = forecast(model, *inputs(sample))
                base, terms = columns(field, sample['query'])
                keys, gram = moments(base, terms, sample['observed'])
                stats[site].append(gram)
                np.savez_compressed(weights/f'{donor}.npz', ids=sample['ids'], excluded=site,
                                    cdf=field['adapted'], gram=gram, terms=keys)
            print(donor, flush=True)
    full, ablated = fit(keys, pooled(stats))
    assert len(full) == 22 and len(ablated) == 17
    spec = {DEPTH: full, 'shared_only': ablated, 'training': seen,
            'network_sha256': hashlib.sha256((weights/'depth_none.pt').read_bytes()).hexdigest()}
    if output.exists():
        assert json.loads(output.read_text()) == spec
    else:
        output.write_text(json.dumps(spec, indent=2, allow_nan=False)+'\n')


def panel(root, path, digest):
    field = {}
    with np.load(path) as sample:
        ids = sample['ids']
    for group in ('neural', 'traditional', 'public/kumo'):
        with np.load(root/group/path.name) as block:
            assert block['source'] == digest
            np.testing.assert_array_equal(block['ids'], ids)
            cdf = block['cdf']
            if group == 'public/kumo':
                field['kumo'] = cdf
            else:
                for i, key in enumerate(block['names'].tolist()):
                    if key in REQUIRED:
                        field[key] = cdf[i]
    assert set(field) == set(REQUIRED)
    return ids, field


def issue(root, weights, spec, site):
    if (root/'outcomes').exists():
        raise ValueError('Already unmasked')
    assert hashlib.sha256((weights/'depth_none.pt').read_bytes()).hexdigest() == spec['network_sha256']
    model = load_model(weights)
    folder = root/'depth_predictions'
    folder.mkdir(exist_ok=True)
    files, _ = roster(root, site)
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        ids, field = panel(root, path, digest)
        with np.load(path) as sample:
            field['adapted'] = forecast(model, *inputs(sample))
            values = predictions(field, sample['query'], spec)
        dest = folder/path.name
        if not dest.exists():
            np.savez(dest, source=digest, ids=ids, names=ADDITIONS, cdf=values)
        np.testing.assert_array_equal(bank(dest, ids, digest), values)
        print(path.stem, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('weights', type=Path)
    cli.add_argument('coefficients', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--fit', type=Path, help='Opened 27-donor historical fusion directory')
    action.add_argument('--issue', type=Path, help='Transfer study directory')
    cli.add_argument('--site', choices=SITES)
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.fit:
        fit_development(args.fit, args.weights, args.coefficients)
    elif args.site:
        issue(args.issue, args.weights, json.loads(args.coefficients.read_bytes()), args.site)
    else:
        cli.error('Choose the receiving site to issue')
