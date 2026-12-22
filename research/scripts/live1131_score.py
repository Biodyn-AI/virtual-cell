"""Score reciprocal predictions after issuance on both independent acquisitions."""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
from scripts import live1131_fit as fit


def group_loss(fields, group, y, p, site):
    keep = np.isfinite(y).all(1)
    raw = ((p-y[:, :, None])**2).sum(1)
    values, units = [], []
    for field in np.unique(fields):
        rows = (fields == field) & keep
        if not rows.any():
            raise ValueError(f'No eligible outcomes in {field}')
        values.append(raw[rows].mean(0))
        units.append(np.unique(group[rows]).item())
    if site == 'Colorado':
        return np.array(values)
    return np.array([np.mean(np.array(values)[np.array(units) == i], axis=0) for i in np.unique(units)])


def compare(loss, names, candidate):
    k, m = loss.shape
    index = names.index(candidate)
    other = np.arange(m) != index
    point = loss.mean(0)
    leader = int(np.argmin(np.where(other, point, np.inf)))
    gain = 100*(1-point[index]/point[leader]) if point[leader] else None
    def margins(sample):
        return sample[:, other].min(1) - sample[:, index]
    omit = margins((loss.sum(0)-loss)/(k-1))
    if k <= 3:
        samples = loss[np.array(list(product(range(k), repeat=k)))].mean(1)
    else:
        samples = np.random.default_rng(1131).multinomial(k, np.full(k, 1/k), 8192) @ loss/k
    return {'loss': point[index], 'best': names[leader], 'best_loss': point[leader],
            'gain_percent': gain, 'min_omission': omit.min(),
            'absolute_interval95': np.percentile(margins(samples), [2.5, 97.5]).tolist(),
            'pass': bool(gain is not None and gain >= 2 and omit.min() > 0)}


def score(root):
    panels = {}
    for site in fit.SITES:
        a = fit.load(root, site)
        use = a['clock'] >= 7
        truth = a['target'][use]
        fields, groups = a['field'][use], a['group'][use]
        panel = dict(eligible=len(truth), links=int(truth[:, 3].sum()), fields=len(np.unique(fields)))
        panels[site] = panel
        for task, col in [('area', [0]), ('motion', [1, 2]), ('link', [3])]:
            with np.load(root/f'{site}_{task}.npz') as packet:
                for key in ('field', 'clock', 'index', 'group'):
                    np.testing.assert_array_equal(packet[key], a[key][use])
                p = packet['pred']
                names = packet['names'].tolist()
            assert np.isfinite(p).all() and p.shape == (len(truth), len(col), len(names))
            if task == 'link':
                assert p.min() >= 0 and p.max() <= 1
            loss = group_loss(fields, groups, truth[:, col], p, site)
            direct = [n for n in names if n.startswith('direct_')]
            reference = 'always' if task == 'link' else 'static'
            direct_loss = loss[:, [names.index(n) for n in direct]]
            row = dict(direct=compare(direct_loss, direct, 'direct_model'),
                       adapt=compare(loss, names, 'adapt_model'),
                       reference=reference, losses=dict(zip(names, loss.mean(0))),
                       by_unit=loss.tolist())
            panel[task] = row
            print(site, task, panel['eligible'], panel['links'],
                  [(k, round(row[k]['gain_percent'], 3), row[k]['best']) for k in ('direct', 'adapt')])
    return panels


if __name__ == '__main__':
    report = score(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
