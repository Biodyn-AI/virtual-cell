"""Family 208. Reissue the released panel, add fixed independent-study fits and score donors."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_evaluate import validate, verify_stage
from scripts.repeat_surface_fusion import combine, predict, project
from scripts.repeat_surface_score import (GRID, envelope, loss_table, median_error,
                                          pair_indices, permuted_scores)

STUDY_ALPHA = .05 / (208 * 209)
NOMINEE = 'compact_0.001'
SITES = ('Oxford', 'Cambridge')


def fitted(names, cdf, query, baseline, spec):
    if names != baseline['methods']:
        raise ValueError('Frozen weights do not match CDF order')
    result = {key: project(combine(cdf, np.array(w))) for key, w in baseline['base'].items()}
    # Centering, depth estimation and projection operate within one donor at a time.
    relevant = {name: cdf[names.index(name)] for name in spec['required']}
    for label, weights in baseline['residual'].items():
        result[label] = predict(relevant, query, weights)
    result[spec['proposal']] = predict(relevant, query, spec['weights'])
    return result


def resample(scores, names, draws=65536, detailed=False):
    return envelope(scores, names, len(names)-1, draws=draws, seed=208, detailed=detailed,
                    alpha=STUDY_ALPHA, two_sites=True)


def roster(root, site):
    info = json.loads((root / (site + '.json')).read_text())
    assert info['site'] == site
    files = sorted((root / 'calibration').glob(site + '-*.npz'))
    assert {path.stem for path in files} == set(info['donors'])
    return files, [info['donors'][path.stem]['pool'] for path in files]


def verified_arrays(root, path):
    ids, names, cdf = validate(root, path)
    with np.load(root / 'confirmation' / path.name) as block:
        assert block['source'] == hashlib.sha256(path.read_bytes()).hexdigest()
        np.testing.assert_equal(ids, block['ids'])
        names.extend(block['names'].tolist())
        values = block['cdf']
    assert len(set(names)) == len(names) == 65 and names[-1] == NOMINEE
    assert values.shape == (6, 768, 7, len(GRID)-1)
    if not (values.min() >= 0 and values.max() <= 1 and np.diff(values).min() >= -1.e-6):
        raise ValueError('Invalid confirmation CDF')
    return ids, names, np.concatenate([cdf, values])


def issue(root, site):
    folder = root / 'confirmation'
    folder.mkdir(exist_ok=True)
    spec = json.loads(Path('results/repeat_surface_fusion_future.json').read_text())
    baseline = json.loads(Path('results/repeat_surface_transfer_baselines.json').read_text())
    assert spec['proposal'] == NOMINEE
    entries = {}
    files, _ = roster(root, site)
    for path in files:
        dest = folder / path.name
        ids, names, cdf = validate(root, path)
        with np.load(path) as sample:
            field = fitted(names, cdf, sample['query'], baseline, spec)
        forecast = np.array(list(field.values()), dtype='float32')
        if not dest.exists():
            np.savez_compressed(dest, cdf=forecast, names=list(field), ids=ids,
                                source=hashlib.sha256(path.read_bytes()).hexdigest())
        del cdf
        _, methods, predictions = verified_arrays(root, path)
        np.testing.assert_equal(predictions[-len(field):], forecast)
        entries[path.stem] = hashlib.sha256(predictions.tobytes()).hexdigest()
        print(path.stem, flush=True)
    record = dict(nominee=NOMINEE, methods=methods, entries=entries)
    output = root / (site + '_bank.json')
    if output.exists():
        assert json.loads(output.read_text()) == record
    else:
        output.write_text(json.dumps(record, indent=2) + '\n')


def order(names):
    i, j = pair_indices(len(names), len(names) - 1)
    pairs = [names[a] + '+' + names[b] for a, b in zip(i, j)]
    return [*names[:-1], *pairs, names[-1]]


def ordered_loss(cdf, y):
    raw = loss_table(cdf, y, len(cdf)-1)
    return np.r_[raw[:len(cdf)-1], raw[len(cdf):], raw[len(cdf)-1]]


def measure(root, site):
    bank = json.loads((root / (site + '_bank.json')).read_text())
    files, pools = roster(root, site)
    rng = np.random.default_rng(20261214208)
    cells, markers, medians, random, overflow = [], [], [], [], []
    for path in files:
        ids, names, cdf = verified_arrays(root, path)
        assert names == bank['methods'] and bank['nominee'] == NOMINEE
        assert hashlib.sha256(cdf.tobytes()).hexdigest() == bank['entries'][path.stem]
        with np.load(root / 'outcomes' / path.name) as observed:
            np.testing.assert_equal(ids, observed['ids'])
            y = observed['y']
        assert y.shape == (768, 7) and np.isfinite(y).all() and y.min() >= 0
        markers.append([ordered_loss(cdf[:, :, j:j+1], y[:, j:j+1]) for j in range(7)])
        cells.append(ordered_loss(cdf, y))
        medians.append(median_error(cdf, y))
        random.append(permuted_scores(cdf[-1], y, rng))
        overflow.append((y > GRID[-1]).sum(0))
        print(path.stem, flush=True)
    methods = order(names)
    assert len(methods) == len(set(methods)) == 2081
    scores, by_target, shuffled = map(np.array, (cells, markers, random))
    np.testing.assert_allclose(scores, by_target.mean(1), atol=1e-10)
    primary = resample(scores, methods, detailed=True)
    identity = resample(np.c_[shuffled.mean(1), scores[:, -1]], ['random', NOMINEE])
    identity['permutation_p'] = float((1 + (shuffled.mean(0) <= scores[:, -1].mean()).sum())
                                       / (1 + shuffled.shape[1]))
    grouped = np.array([scores[np.array(pools) == name].mean(0) for name in sorted(set(pools))])
    earlier = [k for k, label in enumerate(methods)
               if all(name in names[:59] for name in label.split('+'))] + [len(methods)-1]
    marker_stats = {key: resample(by_target[:, i], methods, draws=8192)
                    for i, key in enumerate(TARGETS)}
    return dict(primary=primary, by_marker=marker_stats, assignment=identity,
                technical_groups=resample(grouped, methods, draws=16384) if len(grouped) > 1 else None,
                single=resample(scores[:, [*range(len(names)-1), -1]], names),
                original=resample(scores[:, earlier], [methods[i] for i in earlier]),
                median_singles=resample(np.array(medians), names, detailed=True),
                donors=[f.stem for f in files], pools=pools, grid_overflow=np.array(overflow).tolist(),
                methods=methods, scores=scores.tolist(), marker_scores=by_target.tolist(),
                median_errors=np.array(medians).tolist(), shuffle_scores=shuffled.tolist())


def score(root, path):
    issued = verify_stage(root, 'issued')
    sites = {site: measure(root, site) for site in SITES}
    result = dict(protocol=208, nominee=NOMINEE, sites=sites, issued=issued, markers=list(TARGETS),
                  grid=GRID.tolist())
    encoded = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == encoded
    else:
        path.write_bytes(gzip.compress(encoded, mtime=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--issue', choices=SITES)
    action.add_argument('--score', type=Path)
    args = parser.parse_args()
    if args.issue:
        issue(args.root, args.issue)
    else:
        score(args.root, args.score)
