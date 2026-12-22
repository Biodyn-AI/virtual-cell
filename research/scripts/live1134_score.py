"""Audit film identity and test local predictions in early and late windows."""
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np
from scripts import live1131_fit as fit
from scripts import live1131_score as original


def roster(rows, site, restricted=False):
    if site == 'Colorado':
        expected = {f'{letter}-{n:02d}': i for i, letter in enumerate('CDE') for n in range(2, 12)}
        if restricted:
            for field in ('E-06', 'E-08'):
                del expected[field]
    else:
        expected = {f'Raw_{c}{gel}_R{r}': r-1 for c in ('CTRL', 'MYO10') for gel in ('', '_Collagen')
                    for r in range(1, 4)}
    for t in range(7, 12):
        use = rows['clock'] == t
        observed = set(zip(rows['field'][use], rows['group'][use]))
        if observed != set(expected.items()):
            raise ValueError(f'Field roster or group mismatch at {t}')


def field_loss(y, p, names, fields, group, site):
    # Evaluate squared errors of equal mixtures by their Gram matrix.
    # This avoids materializing cell-by-pair prediction tensors.
    controls = [i for i, k in enumerate(names) if k != 'collective_model']
    pairs = list(combinations(controls, 2))
    labels = names+[names[i]+'+'+names[j] for i, j in pairs]
    vectors, runs = [], []
    for field in np.unique(fields):
        keep = (fields == field) & np.isfinite(y).all(1)
        if not keep.any():
            raise ValueError('Missing field in conditional comparison')
        residual = (p[keep]-y[keep, :, None]).reshape(-1, p.shape[-1])
        gram = (residual.T @ residual)/keep.sum()
        d = np.diag(gram)
        vectors.append(np.r_[d, [(d[i]+d[j]+2*gram[i, j])/4 for i, j in pairs]])
        runs.append(np.unique(group[keep]).item())
    matrix = np.array(vectors)
    if site == 'Turku':
        matrix = np.array([matrix[np.array(runs) == r].mean(0) for r in range(3)])
    np.testing.assert_allclose(matrix[:, :len(names)], original.group_loss(fields, group, y, p, site), atol=1e-12)
    return matrix, labels


def assess(root, site, window):
    path = root/'collective'/window
    rows = fit.load(path, site)
    roster(rows, site, (path/'restricted28').exists())
    test = rows['clock'] >= 7
    report = dict(eligible=int(test.sum()), links=int(rows['target'][test, 3].sum()))
    for task, col in [('area', [0]), ('motion', [1, 2]), ('link', [3])]:
        with np.load(path/f'{site}_{task}.npz') as packet:
            for k in ('index', 'field', 'clock', 'group'):
                np.testing.assert_array_equal(rows[k][test], packet[k])
            names, p = packet['names'].tolist(), packet['pred']
        if window == 'early':
            with np.load(root/f'{site}_{task}.npz') as ref:
                for idx, name in enumerate(ref['names']):
                    if name.startswith('local_'):
                        j = names.index(name.replace('local_', 'old_'))
                        np.testing.assert_allclose(ref['pred'][:, :, idx], p[:, :, j], atol=1e-10)
        y = rows['target'][test][:, col]
        loss, labels = field_loss(y, p, names, rows['field'][test], rows['group'][test], site)
        paired = original.compare(loss, labels, 'collective_model')
        baseline = original.compare(loss[:, [names.index('old_model'), names.index('collective_model')]],
                                    ['old_model', 'collective_model'], 'collective_model')
        report[task] = dict(full=paired, matched=baseline,
                            individual=dict(zip(names, loss.mean(0)[:len(names)])),
                            alternatives=len(labels)-1)
        print(site, window, task, paired['gain_percent'], baseline['gain_percent'], paired['best'])
    return report


if __name__ == '__main__':
    root = Path(sys.argv[1])
    summary = {s+'_'+w: assess(root, s, w) for s, w in
               [('Colorado', 'early'), ('Turku', 'early'), ('Turku', 'late')]}
    with Path(sys.argv[2]).open('x') as out:
        json.dump(summary, out, indent=2, allow_nan=False)
        out.write('\n')
