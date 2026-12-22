"""Add an official CytoVI fit and all its eligible pairings to each symmetric comparison."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_confirmation import NOMINEE, SITES, order, roster
from scripts.repeat_surface_confirmation_sensitivity import WEIGHTS
from scripts.repeat_surface_depth_scores import DEPTH, inputs, summarize
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_score import GRID, WIDTHS


def additions(cdf, specialist, y):
    """Return CytoVI first and then its equally weighted combination with each entry."""
    truth = y[..., None] <= GRID[:-1]
    error = specialist.astype(float)-truth
    loss = ((error**2) @ WIDTHS).mean()
    pairs = []
    for forecast in cdf:
        pair_error = .5*(forecast.astype(float)-truth+error)
        pairs.append(((pair_error**2) @ WIDTHS).mean())
    return np.r_[loss, pairs]


def expand_scores(names, extra, original, nominee):
    prefix = 'previous_' if nominee == NOMINEE else ''
    labels = original[prefix+'methods']
    previous = np.asarray(original[prefix+'scores'])
    mask = [i for i, label in enumerate(names) if label != nominee]
    rivals = [names[i] for i in mask]
    if order(rivals+[nominee]) != labels:
        raise ValueError('Wrong nominee or score order')
    methods = [*labels[:-1], 'cytovi', *['cytovi+'+key for key in rivals], nominee]
    scores = np.c_[previous[:, :-1], extra[:, 0], extra[:, np.array(mask)+1], previous[:, -1]]
    return methods, scores


def conventional(methods, scores, allowed):
    indices = [i for i, key in enumerate(methods[:-1]) if set(key.split('+')) <= allowed]
    indices.append(len(methods)-1)
    return [methods[i] for i in indices], scores[:, indices]


def specialist_forecast(root, path):
    with np.load(path) as sample, np.load(root/'cytovi'/path.name) as block:
        assert block['source'] == hashlib.sha256(path.read_bytes()).hexdigest()
        np.testing.assert_array_equal(block['ids'], sample['ids'])
        cdf = block['cdf']
    if (cdf.shape != (768, 7, len(WIDTHS)) or cdf.dtype != np.float32
            or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1.e-6)):
        raise ValueError('Invalid CytoVI forecasts')
    return cdf


def measure(root, site, original):
    extra_names = list(json.loads(WEIGHTS.read_text()))
    saved = json.loads((root/(site+'_bank.json')).read_text())
    files, _ = roster(root, site)
    assert original['donors'] == [p.stem for p in files]
    rows = []
    for path in files:
        names, cdf, y = inputs(root, path, saved, extra_names)
        specialist = specialist_forecast(root, path)
        rows.append(additions(cdf, specialist, y))
        del cdf
        print(path.stem, flush=True)
    extra = np.asarray(rows)
    assert names[37:39] == ['transfer_tabicl', 'control']
    allowed = {*names[:38], 'cytovi'}
    report = dict(donors=original['donors'], added=['cytovi']+['cytovi+'+k for k in names],
                  additional_scores=extra.tolist(), conventional={})
    for nominee in (DEPTH, NOMINEE):
        methods, scores = expand_scores(names, extra, original, nominee)
        assert len(set(methods)) == len(methods) == 4657
        stats = summarize(scores, methods, detailed=True)
        report[nominee] = stats
        references, selected = conventional(methods, scores, allowed)
        assert len(references) == 781
        report['conventional'][nominee] = summarize(selected, references)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('symmetric', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    stages = {k: verify_stage(args.root, k) for k in ('issued', 'cytovi_numbers')}
    encoded = args.symmetric.read_bytes()
    base = json.loads(gzip.decompress(encoded))
    assert base['protocol'] == 209 and base['stages']['issued'] == stages['issued']
    sites = {s: measure(args.root, s, base['sites'][s]) for s in SITES}
    payload = dict(sites=sites, stages=stages, symmetric_sha256=hashlib.sha256(encoded).hexdigest())
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if args.output.exists():
        assert gzip.decompress(args.output.read_bytes()) == raw
    else:
        args.output.write_bytes(gzip.compress(raw, mtime=0))
