import csv
import gzip
from itertools import combinations

import numpy as np
import pytest

from scripts.repeat_count_audit import audit_points, check_field, audit_fields
from scripts.repeat_sparse_keys import TARGETS


def toy_points():
    rng = np.random.default_rng(42)
    err = rng.normal(size=(4, 6, 8))
    # Direct residual averages are independent of the stored triangle arithmetic.
    names = ['a', 'b', 'c', 'nominee']
    points = {}
    def add(key, sample):
        risk = (sample**2).mean(axis=-1)
        points[key] = [risk.mean(), *risk]
    for k, x in zip(names, err):
        add(k, x)
    for t in (25, 50, 75):
        for i, j in combinations(range(len(names)), 2):
            add(f'{t}%:{names[i]}+{names[j]}', (t * err[i] + (100 - t) * err[j]) / 100)
    packed = np.stack([(err[i] * err[j]).mean(-1) for i in range(4) for j in range(i, 4)], axis=1)
    return names, points, packed


def save(path, points):
    with gzip.open(path, 'wt') as stream:
        writer = csv.writer(stream)
        writer.writerow(['forecast', 'all', *TARGETS])
        for k, row in points.items():
            writer.writerow([k, *row])


def test_rebuild_every_percentage_and_check_weight_orientation(tmp_path):
    names, points, packed = toy_points()
    path = tmp_path / 'case.csv.gz'
    save(path, points)
    audit = audit_points(path, names, packed)
    assert audit['points'] == 22 and audit['gap'] < 1e-14
    points['25%:a+b'] = points['75%:a+b']
    save(path, points)
    with pytest.raises(ValueError):
        audit_points(path, names, packed)


def test_disallow_changing_roster_and_truncated_stream(tmp_path):
    names, points, packed = toy_points()
    path = tmp_path / 'case.csv.gz'
    save(path, points)
    with pytest.raises(ValueError):
        audit_points(path, names[::-1], packed)
    points.popitem()
    save(path, points)
    with pytest.raises(ValueError):
        audit_points(path, names, packed)


def test_competitor_minimum_ties_and_rank():
    label = ['rival', 'tie', 'third']
    summary = dict(competitors=3, rank=2, winner='rival', loss=2., rival_loss=1.,
                   percent=-100., gain=-1.)
    check_field(label, np.array([1., 2., 3.]), 2., summary)
    check_field(label, np.array([1., 2. - 1e-15, 3.]), 2., summary)
    for changes in (dict(winner='third'), dict(rank=4), dict(percent=-50.), dict(competitors=2)):
        with pytest.raises(ValueError):
            check_field(label, np.array([1., 2., 3.]), 2., summary | changes)


def test_endpoint_roles_hidden_pairs_and_repeats():
    names, points, packed = toy_points()
    report = {}

    def add(key, roster, col=0):
        scores = {k: points[k][col] for k in roster}
        own = points['nominee'][col]
        rival = min(scores, key=scores.get)
        best = scores[rival]
        entry = dict(competitors=len(roster), winner=rival, loss=own, rival_loss=best,
                     rank=1 + sum(v < own for v in scores.values()),
                     percent=100 * (best - own) / best, gain=best - own)
        report[key] = entry
        if key.split('_')[-1] == 'full' and best > own:
            report[key + '_65536'] = entry | dict(draws=65536)

    for k in names[:-1]:
        add(k, [k])
    add('individuals', names[:-1])
    add('with_nominee', [k for k in points if k != 'nominee'])
    groups = {'full': [0, 1, 2], 'standard_plus_public': [0, 2]}
    for key, ids in groups.items():
        subset = [k for k in points if set(k.split(':')[-1].split('+')) <= {names[i] for i in ids}]
        add(key, subset)
        for j, marker in enumerate(TARGETS):
            add(marker + '_' + key, subset, j + 1)
    points['random'] = [1.25]
    add('assignment', ['random'])
    assert audit_fields(names, groups, packed, 1.25, report) == len(report)
    with pytest.raises(ValueError):
        audit_fields(names, groups, packed, 1.25, report | {'extra': {}})
