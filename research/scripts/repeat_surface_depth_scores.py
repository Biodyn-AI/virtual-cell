"""Family 209. Score both nominated methods against symmetric sets of 4,560 competitors."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_confirmation import (NOMINEE, SITES, order, ordered_loss, roster,
                                                 verified_arrays)
from scripts.repeat_surface_confirmation_sensitivity import WEIGHTS
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_score import GRID, envelope, median_error, permuted_scores


DEPTH = 'depth_corrected'
ADDITIONS = ['adapted', 'shared_only', DEPTH]


def rearrange(labels, cdf, nominee):
    """Place the chosen method outside the collection from which rival pairs are formed."""
    if len(labels) != len(set(labels)) or len(labels) != len(cdf):
        raise ValueError('Mislabeled method bank')
    index = labels.index(nominee)
    indices = [i for i in range(len(labels)) if i != index] + [index]
    return [labels[i] for i in indices], cdf[indices]


def summarize(scores, methods, draws=65536, detailed=False):
    return envelope(scores, methods, len(methods)-1, draws, seed=209, detailed=detailed,
                    alpha=.05/(209*210), two_sites=True)


def bank(path, ids, digest):
    with np.load(path) as saved:
        if (saved['source'] != digest or saved['names'].tolist() != ADDITIONS or
                not np.array_equal(ids, saved['ids'])):
            raise ValueError('Incorrect calibration or query identifiers')
        cdf = saved['cdf']
    if (cdf.shape != (3, 768, 7, len(GRID)-1) or cdf.dtype != np.float32
            or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1.e-6)):
        raise ValueError('Invalid depth predictions')
    return cdf


def inputs(root, path, original, extra_names):
    ids, labels, cdf = verified_arrays(root, path)
    digest = hashlib.sha256(cdf.tobytes()).hexdigest()
    assert labels == original['methods'] and digest == original['entries'][path.stem]
    with np.load(root/'sensitivity'/path.name) as block:
        assert block['source'] == digest and block['names'].tolist() == extra_names
        np.testing.assert_array_equal(ids, block['ids'])
        extra = block['cdf']
    depth = bank(root/'depth_predictions'/path.name, ids, hashlib.sha256(path.read_bytes()).hexdigest())
    with np.load(root/'outcomes'/path.name) as saved:
        np.testing.assert_array_equal(ids, saved['ids'])
        y = saved['y']
    assert y.shape == (768, 7) and np.isfinite(y).all() and y.min() >= 0
    return labels+extra_names+ADDITIONS, np.concatenate([cdf, extra, depth]), y


def measure(root, site):
    original = json.loads((root/(site+'_bank.json')).read_text())
    extra_names = list(json.loads(WEIGHTS.read_text()))
    files, pools = roster(root, site)
    rng = np.random.default_rng(20261214208)
    rows, prior, medians, shuffles = [], [], [], []
    for path in files:
        names, cdf, y = inputs(root, path, original, extra_names)
        assert len(names) == 96 and names[-1] == DEPTH
        previous, swapped = rearrange(names, cdf, NOMINEE)
        prior.append(ordered_loss(swapped, y))
        del swapped
        rows.append([ordered_loss(cdf[:, :, j:j+1], y[:, j:j+1]) for j in range(7)])
        medians.append(median_error(cdf, y))
        shuffles.append(permuted_scores(cdf[-1], y, rng))
        del cdf
        print(path.stem, flush=True)
    by_target, prior, shuffled = map(np.array, (rows, prior, shuffles))
    scores = by_target.mean(1)
    methods, previous_methods = order(names), order(previous)
    assert len(set(methods)) == len(set(previous_methods)) == 4561
    # The two contests share all single forecasts and every pair involving neither nominee.
    lookup = {name: j for j, name in enumerate(previous_methods)}
    common = [j for j, name in enumerate(methods) if name in lookup]
    assert len(common) == 96 + 94*93//2
    np.testing.assert_allclose(scores[:, common], prior[:, [lookup[methods[j]] for j in common]],
                               atol=1e-10, rtol=0.)
    identity = summarize(np.c_[shuffled.mean(1), scores[:, -1]], ['random', DEPTH])
    identity['permutation_p'] = float((1 + (shuffled.mean(0) <= scores[:, -1].mean()).sum())
                                       / (1 + shuffled.shape[1]))
    grouped = np.array([scores[np.array(pools) == name].mean(0) for name in sorted(set(pools))])
    return dict(primary=summarize(scores, methods, detailed=True),
                previous=summarize(prior, previous_methods), previous_methods=previous_methods,
                previous_scores=prior.tolist(), assignment=identity,
                technical_groups=summarize(grouped, methods, draws=16384),
                by_marker={key: summarize(by_target[:, j], methods, draws=8192)
                           for j, key in enumerate(TARGETS)},
                median_singles=summarize(np.asarray(medians), names, detailed=True),
                donors=[f.stem for f in files], pools=pools, methods=methods, scores=scores.tolist(),
                marker_scores=by_target.tolist(), median_errors=np.asarray(medians).tolist(),
                shuffle_scores=shuffled.tolist())


def score(root, path):
    stages = {name: verify_stage(root, name) for name in ('issued', 'depth_numbers')}
    sites = {site: measure(root, site) for site in SITES}
    report = dict(protocol=209, nominee=DEPTH, sites=sites, stages=stages, markers=list(TARGETS))
    raw = json.dumps(report, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == raw
    else:
        path.write_bytes(gzip.compress(raw, mtime=0))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    score(args.root, args.output)
