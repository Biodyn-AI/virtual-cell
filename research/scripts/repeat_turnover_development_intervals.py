"""Paired gene uncertainty and physical sample sensitivity in closed retention experiments."""
import io
import json
from pathlib import Path
import sys
import warnings

import numpy as np


def summarize(observed, prediction, names, who, comparisons):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        target = np.nanmedian(observed, axis=1)
    keep = np.isfinite(target)
    error = np.abs(prediction[keep] - target[keep, None])
    rivals = np.arange(len(names)) != who
    differences = error - error[:, who, None]
    rng = np.random.default_rng(128765)
    draws = []
    for _ in range(128):
        counts = rng.multinomial(len(error), np.full(len(error), 1 / len(error)), size=64)
        means = counts @ differences / len(error)
        draws.append(np.column_stack([means[:, rivals].min(1), *(means[:, names.index(c)] for c in comparisons)]))
    stats = {'strongest_reselected': {'estimate': float(differences.mean(0)[rivals].min())}}
    stats.update({c: {'estimate': float(differences[:, names.index(c)].mean())} for c in comparisons})
    for value, interval in zip(stats.values(), np.quantile(np.vstack(draws), [.025, .975], axis=0).T, strict=True):
        value['fixed_physical_gene_ci95'] = interval.tolist()
    physical = []
    for index in range(observed.shape[1]):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            measured = np.nanmedian(np.delete(observed, index, axis=1), axis=1)
        ok = np.isfinite(measured)
        loss = np.abs(prediction[ok]-measured[ok, None]).mean(0)
        physical.append(float(loss[rivals].min()-loss[who]))
    return dict(observed=int(keep.sum()), gene_draws=8192, margins=stats, leave_one_physical_out_vs_strongest=physical)


def worker(stream):
    with np.load(stream) as b:
        names = b['names'].tolist()
        return summarize(b['observed'], b['values'], names, names.index(b['nominee'].item()), b['comparisons'].tolist())


def review(root, stage, adapter, nominee, comparisons, previous=()):
    from repeat_p21_barr_issue import remote
    from repeat_turnover_external_data import digest
    from repeat_turnover_sparse_source import save_json

    code = Path(__file__).read_text(); report = {}
    original = json.loads((root/'scores.json').read_text())
    for site in ('colorado', 'padova', 'colorado_diff'):
        physical = root/(site+'_truth.npz')
        if digest(physical) != original['sites'][site]['truth_sha256']:
            raise ValueError('Historical target has changed')
        with np.load(root/'models'/(site+'_issued.npz')) as b:
            ids, names, predictions = b['ids'], b['names'].tolist(), [b['values']]
        for folder in (*previous, stage):
            with np.load(folder/(site+'_forecast.npz')) as b:
                np.testing.assert_equal(b['ids'], ids)
                names.extend(b['names'].tolist()); predictions.append(b['values'])
        if len(set(names)) != len(names):
            raise ValueError('Duplicate historical comparison names')
        with np.load(physical) as b:
            lookup = dict(zip(b['ids'], range(len(b['ids'])), strict=True))
            observed = b['late'][[lookup[v] for v in ids]]; samples=b['physical'].tolist()
        data = io.BytesIO()
        np.savez_compressed(data,observed=observed,values=np.column_stack(predictions),names=names,nominee=nominee,comparisons=comparisons)
        report[site] = json.loads(remote(adapter,code,data.getvalue())); report[site]['physical']=samples
    save_json(stage/'uncertainty.json',dict(nominee=nominee, sites=report, source=digest(Path(__file__))))


if __name__ == '__main__':
    if len(sys.argv)==1:
        print(json.dumps(worker(io.BytesIO(sys.stdin.buffer.read())),allow_nan=False))
    else:
        review(*(Path(p) for p in sys.argv[1:4]),sys.argv[4],sys.argv[5:])
