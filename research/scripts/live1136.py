"""Exploratory hindsight ceiling on any two-way mixture of microscopy rivals."""
import json
from pathlib import Path
import sys

import numpy as np
from scripts import live1131_fit as fit


def best(g, names):
    i, j = np.triu_indices(len(g))
    u, v, cross = g[i, i], g[j, j], g[i, j]
    denom = u+v-2*cross
    w = np.clip(np.divide(v-cross, denom, out=np.zeros_like(v, dtype=float), where=denom>1.e-15), 0, 1)
    loss = u*w**2+v*(1-w)**2+2*w*(1-w)*cross
    k = loss.argmin()
    return dict(first=names[i[k]], second=names[j[k]], first_weight=w[k], loss=loss[k])


def grams(errors, fields, groups):
    by_unit = {}
    for key in np.unique(fields):
        keep = fields == key
        unit = np.unique(groups[keep]).item()
        x = errors[keep].reshape(-1, errors.shape[-1])
        by_unit.setdefault(unit, []).append((x.T@x)/keep.sum())
    return np.array([np.mean(block, 0) for block in by_unit.values()])


def compare(g, names):
    pair = best(g[1:, 1:], names[1:])
    single = np.diag(g)[1:].argmin()+1
    return dict(model=g[0, 0], single=names[single], single_loss=g[single, single],
                single_gain=100*(1-g[0, 0]/g[single, single]), pair=pair,
                pair_gain=100*(1-g[0, 0]/pair['loss']))


def inputs(root, site, task):
    rows = fit.load(root, site)
    test = rows['clock'] >= 7
    y = rows['target'][test][:, {'area': [0], 'motion': [1, 2], 'link': [3]}[task]]
    valid = np.isfinite(y).all(1)
    pool = {}
    for folder in (root, root/'collective'/'early'):
        with np.load(folder/f'{site}_{task}.npz') as packet:
            for k in ('index', 'field', 'clock', 'group'):
                np.testing.assert_array_equal(packet[k], rows[k][test])
            for name, vec in zip(packet['names'], packet['pred'].transpose(2, 0, 1), strict=True):
                if not name.startswith('old_'):
                    pool[str(name)] = vec[valid]
    order = ['adapt_model']+sorted(set(pool)-{'adapt_model'})
    errors = np.stack([pool[k]-y[valid] for k in order], axis=2)
    f = rows['field'][test][valid]
    groups = f if site == 'Colorado' else rows['group'][test][valid]
    return order, grams(errors, f, groups)


def benchmark(root):
    summary = {}
    recorded = json.loads((root/'scores.json').read_text())
    for task in fit.TASKS:
        blocks = {}
        common = None
        values = {}
        for site in fit.SITES:
            names, g = inputs(root, site, task)
            if common is not None:
                assert names == common
            common = names
            blocks[site] = g.mean(0)
            report = compare(blocks[site], names)
            assert abs(report['model']-recorded[site][task]['adapt']['loss']) < 1.e-12
            omitted = [compare((g.sum(0)-x)/(len(g)-1), names) for x in g]
            for metric in ('single_gain', 'pair_gain'):
                report[metric+'_omission_range'] = [fn(r[metric] for r in omitted) for fn in (min, max)]
            values[site] = report
        values['shared'] = compare(np.mean(list(blocks.values()), axis=0), common)
        summary[task] = values
        print(task, [(k, round(v['single_gain'], 4), round(v['pair_gain'], 4)) for k, v in values.items()])
    return summary


if __name__ == '__main__':
    summary = benchmark(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as out:
        json.dump(summary, out, indent=2, allow_nan=False)
        out.write('\n')
