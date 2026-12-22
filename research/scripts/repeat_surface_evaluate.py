"""Validate frozen forecast banks, extract registered query outcomes and evaluate by donor."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_data import split, TARGETS
from scripts.repeat_surface_score import (GRID, envelope, loss_table, median_error,
                                          pair_indices, permuted_scores)

PUBLIC = ('tabdpt', 'tabicl', 'kumo', 'transfer_tabdpt', 'transfer_tabicl')


def validate(root, source):
    with np.load(source) as sample:
        ids = sample['ids']
        assert len(ids) == len(set(ids)) == 768 and len(sample['reference_ids']) == 128
        assert set(sample['reference_ids']).isdisjoint(ids)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    names, arrays = [], []
    for group in ('traditional', *['public/' + engine for engine in PUBLIC], 'neural'):
        with np.load(root / group / source.name) as block:
            assert block['source'] == digest
            np.testing.assert_array_equal(block['ids'], ids)
            cdf = block['cdf']
            labels = block['names'].tolist() if 'names' in block else [group.split('/')[-1]]
            if cdf.ndim == 3:
                cdf = cdf[None]
            assert cdf.shape == (len(labels), len(ids), len(TARGETS), len(GRID) - 1)
            if not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5):
                raise ValueError(f'Invalid distribution in {source.name}, {group}')
            names.extend(labels)
            arrays.append(cdf)
    assert len(set(names)) == len(names)
    return ids, names, np.concatenate(arrays)


def preflight(root, nominee):
    banks = {}
    for site, count in [('Novartis', 16), ('FredHutch', 11)]:
        sources = sorted((root / 'calibration').glob(site + '-*.npz'))
        assert len(sources) == count
        for source in sources:
            ids, names, forecasts = validate(root, source)
            if banks:
                assert names == banks['methods']
            banks['methods'] = names
            banks[source.stem] = hashlib.sha256(forecasts.tobytes()).hexdigest()
    assert nominee in names
    banks['nominee'] = nominee
    path = root / 'banks.json'
    if path.exists():
        assert json.loads(path.read_text()) == banks
    else:
        path.write_text(json.dumps(banks, indent=2) + '\n')
    print(nominee, len(names), 'methods on 27 samples', flush=True)


def verify_stage(root, stage):
    receipt = json.loads((root / (stage + '.json')).read_text())
    manifest = (root / (stage + '.sha256')).read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == receipt['release']
    for row in manifest.decode().splitlines():
        digest, name = row.split('  ', 1)
        with (root / name).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest, name
    return receipt


def evaluate(root, site, banks, rng):
    paths = sorted((root / 'calibration').glob(site + '-*.npz'))
    names = banks['methods']
    nominee = names.index(banks['nominee'])
    i, j = pair_indices(len(names), nominee)
    all_names = names + [names[k] + '+' + names[l] for k, l in zip(i, j)]
    assert len(set(all_names)) == len(all_names)
    losses, per_marker, median, shuffles, overflows = [], [], [], [], []
    outcomes = root / 'outcomes'
    outcomes.mkdir(exist_ok=True)
    for source in paths:
        ids, methods, cdf = validate(root, source)
        assert names == methods and hashlib.sha256(cdf.tobytes()).hexdigest() == banks[source.stem]
        observation = split(root / 'sources', *source.stem.split('-', 1), outcomes=True)
        np.testing.assert_array_equal(ids, observation['ids'])
        y = observation['y']
        assert y.shape == (len(ids), 7) and y.min() >= 0
        target = outcomes / source.name
        if not target.exists():
            np.savez_compressed(target, **observation)
        else:
            with np.load(target) as saved:
                np.testing.assert_array_equal(saved['ids'], ids)
                np.testing.assert_array_equal(saved['y'], y)
        losses.append(loss_table(cdf, y, nominee))
        overflows.append((y > GRID[-1]).sum(0))
        per_marker.append([loss_table(cdf[:, :, k:k+1], y[:, k:k+1], nominee) for k in range(7)])
        np.testing.assert_allclose(np.mean(per_marker[-1], axis=0), losses[-1], atol=1e-10)
        median.append(median_error(cdf, y))
        shuffles.append(permuted_scores(cdf[nominee], y, rng))
        print('Scored', source.stem, flush=True)
    errors = np.array(losses)
    primary = envelope(errors, all_names, nominee, detailed=True)
    marker_scores = np.array(per_marker)
    by_marker = {name: envelope(marker_scores[:, k], all_names, nominee, draws=8192)
                 for k, name in enumerate(TARGETS)}
    shuffled = np.array(shuffles)
    assignment = envelope(np.c_[errors[:, nominee], shuffled.mean(1)], ['model', 'random'], 0)
    assignment['permutation_p'] = float((1 + (shuffled.mean(0) <= errors[:, nominee].mean()).sum())
                                         / (1 + shuffled.shape[1]))
    assignment['random_loss_range'] = [float(shuffled.mean(0).min()), float(shuffled.mean(0).max())]
    subsets = {'single': [name for name in names if name != banks['nominee']],
               'traditional_and_public': names[:names.index(PUBLIC[-1])+1],
               'public': list(PUBLIC)}
    comparisons = {}
    for label, subset in subsets.items():
        subset_names = [banks['nominee']] + subset
        for p, q in zip(i, j):
            if label != 'single' and names[p] in subset and names[q] in subset:
                subset_names.append(names[p] + '+' + names[q])
        columns = [all_names.index(v) for v in subset_names]
        comparisons[label] = envelope(errors[:, columns], subset_names, 0)
    summary = dict(primary=primary, by_marker=by_marker, assignment=assignment, comparisons=comparisons,
                   median_error_singles=envelope(np.array(median), names, nominee, detailed=True),
                   donor_ids=[p.stem for p in paths], counts_above_grid=np.array(overflows).tolist(),
                   query_cells=len(paths)*768, scores=errors.tolist(), methods=all_names,
                   per_marker_scores=marker_scores.tolist(), median_error=np.array(median).tolist(),
                   shuffle_scores=shuffled.tolist())
    if site == 'Novartis':
        labels = [0 if 'Healthy' in p.stem else 1 if int(p.stem.split('_')[-1]) <= 4 else 2
                  for p in paths]
        batches = np.array([errors[np.array(labels) == k].mean(0) for k in range(3)])
        summary['technical_batch_labels'] = labels
        summary['equal_batch'] = envelope(batches, all_names, nominee, draws=8192)
    return summary


def score(root, output):
    stages = {name: verify_stage(root, name) for name in ('issued', 'cohorts')}
    banks = json.loads((root / 'banks.json').read_text())
    rng = np.random.default_rng(20261214)
    studies = {site: evaluate(root, site, banks, rng) for site in ('Novartis', 'FredHutch')}
    report = dict(protocol=201, stages=stages, nominee=banks['nominee'], markers=list(TARGETS),
                  grid=GRID.tolist(), sites=studies)
    raw = json.dumps(report, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    if output.exists():
        assert gzip.decompress(output.read_bytes()) == raw
    else:
        output.write_bytes(gzip.compress(raw, mtime=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--preflight', metavar='NOMINEE')
    action.add_argument('--score', type=Path)
    args = parser.parse_args()
    if args.preflight:
        preflight(args.root, args.preflight)
    else:
        score(args.root, args.score)
