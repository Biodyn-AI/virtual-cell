"""Additional family 208 check against the entire historical tuning set and its pairs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_confirmation import (NOMINEE, SITES, order, ordered_loss, resample,
                                                 roster, verified_arrays)
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_fusion import INPUTS, design, project

WEIGHTS = Path('results/repeat_surface_confirmation_sensitivity_weights.json')


def extra_forecasts(names, cdf, query, weights):
    """Share the exact same input features across all 28 fixed fits for one donor."""
    base, columns = design({k: cdf[names.index(k)] for k in INPUTS}, query)
    forecasts = np.empty((len(weights), *base.shape), dtype='float32')
    for i, coef in enumerate(weights.values()):
        values = base.copy()
        for key, coefficient in coef.items():
            values += coefficient*columns[key]
        forecasts[i] = project(values)
    return forecasts


def expanded(names, primary, labels, extra):
    all_names = [*names[:-1], *labels, names[-1]]
    if names[-1] != NOMINEE or len(all_names) != len(set(all_names)):
        raise ValueError('Invalid order or duplicate method')
    return all_names, np.concatenate([primary[:-1], extra, primary[-1:]])


def evaluate(root, site, issue=False):
    bank = json.loads((root / (site + '_bank.json')).read_text())
    weights = json.loads(WEIGHTS.read_text())
    folder = root / 'sensitivity'
    if issue:
        if (root / 'outcomes').exists():
            raise ValueError('Cannot issue after unmasking')
        folder.mkdir(exist_ok=True)
    files, _ = roster(root, site)
    rows = []
    for path in files:
        ids, names, cdf = verified_arrays(root, path)
        assert names == bank['methods'] and bank['nominee'] == NOMINEE
        digest = hashlib.sha256(cdf.tobytes()).hexdigest()
        assert digest == bank['entries'][path.stem]
        dest = folder / path.name
        if issue:
            with np.load(path) as sample:
                new = extra_forecasts(names, cdf, sample['query'], weights)
            if not dest.exists():
                np.savez(dest, names=list(weights), ids=ids, cdf=new, source=digest)
        with np.load(dest) as saved:
            np.testing.assert_array_equal(saved['ids'], ids)
            assert saved['source'] == digest and saved['names'].tolist() == list(weights)
            extra = saved['cdf']
        assert extra.shape == (28, *cdf.shape[1:]) and extra.dtype == np.float32
        assert extra.min() >= 0 and extra.max() <= 1 and np.diff(extra).min() >= 0
        if issue:
            np.testing.assert_array_equal(new, extra)
        else:
            labels, forecasts = expanded(names, cdf, list(weights), extra)
            with np.load(root / 'outcomes' / path.name) as observed:
                np.testing.assert_array_equal(ids, observed['ids'])
                y = observed['y']
            assert y.shape == (768, 7) and np.isfinite(y).all() and y.min() >= 0
            rows.append(ordered_loss(forecasts, y))
            del forecasts
        print(path.stem, flush=True)
    if not issue:
        methods = order(labels)
        assert len(set(methods)) == len(methods) == 4279
        scores = np.asarray(rows)
        return dict(donors=[p.stem for p in files], methods=methods, scores=scores.tolist(),
                    primary=resample(scores, methods, detailed=True))


def score(root, path):
    stages = {name: verify_stage(root, name) for name in
              ['issued', *(s + '_sensitivity' for s in SITES)]}
    sites = {site: evaluate(root, site) for site in SITES}
    report = dict(protocol=208, nominee=NOMINEE, sites=sites, stages=stages)
    raw = json.dumps(report, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == raw
    else:
        path.write_bytes(gzip.compress(raw, mtime=0))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--issue', choices=SITES)
    action.add_argument('--score', type=Path)
    args = cli.parse_args()
    if args.issue:
        evaluate(args.root, args.issue, issue=True)
    else:
        score(args.root, args.score)
