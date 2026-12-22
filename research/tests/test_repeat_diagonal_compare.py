"""Synthetic study 357 checks for equal pair weighting, rival selection and reassignment."""
import numpy as np
from itertools import permutations
from scripts.repeat_diagonal_compare import field, weights, resample, compare, assignment


def example():
    return dict(pair=np.array(['a', 'a', 'b', 'c', 'c', 'c']), line=np.array(['a', 'b', 'a', 'a', 'b', 'b']),
                plate=np.array(['z', 'z', 'y', 'x', 'x', 'x']))


def test_repeated_rows_are_weighted_within_pair():
    groups = example()
    point = weights(groups)
    np.testing.assert_allclose(point, [1/6, 1/6, 1/3, 1/9, 1/9, 1/9])
    omission = weights(groups, omit=('line', 'a'))
    np.testing.assert_allclose(omission, [0, .5, 0, 0, .25, .25])
    values = np.array([[0., 0., 0., 10., 10., 10.], [8., 2., 4., 7., 8., 2.], [1., 5., 8., 1., 0., 0.]])
    labels, predictions = field(['a', 'b', 'ours'], values)
    assert labels == ['a', 'b', 'a+b', '25:a+b', '75:a+b', 'ours']
    np.testing.assert_allclose(predictions[3], .25*values[0] + .75*values[1])


def test_bootstrap_against_literal_cluster_products():
    groups = example()
    rng = np.random.default_rng(42)
    streams = {}
    for key, labels in groups.items():
        keys = np.unique(labels)
        counts = rng.multinomial(len(keys), np.full(len(keys), 1/len(keys)), size=236)
        streams[key] = [dict(zip(keys, row)) for row in counts]
    rows = []
    for i in range(236):
        p, l, b = [v[i] for v in streams.values()]
        total = np.zeros(6)
        for group in p:
            ix = np.flatnonzero(groups['pair'] == group)
            v = np.array([l[groups['line'][j]]*b[groups['plate'][j]] for j in ix])
            if v.sum():
                total[ix] = p[group]*v/v.sum()
        if total.sum():
            rows.append(total/total.sum())
    observed = resample(groups, 236, 42, False)
    assert len(rows) < 236
    np.testing.assert_allclose(observed, rows)


def test_select_each_rival_in_each_draw():
    groups = example()
    x = np.array([[1., 5., 3., 1., 6., 3.], [4., 1., 3., 4., 1., 5.], [1., 1., 2., 2., 2., 3.]])
    draws = resample(groups, 512, 357, True)
    stats = compare(groups, x, ['x','y','ours'], {'field': ['x', 'y'], 'x': ['x']}, 512, pair_only=True)
    truth = draws @ x.T
    assert stats['field']['usable']==512 and stats['field']['competitors']==2
    for name, winner in [('field', truth[:,:2].min(1)), ('x', truth[:,0])]:
        expected = np.quantile(winner-truth[:,2], [.0125,.9875])
        np.testing.assert_allclose(stats[name]['interval97_5'], expected)
        assert len(stats[name]['omissions']) == 8


def test_assignment_matches_all_permutations():
    groups = example()
    estimate = np.arange(6.)
    y = np.array([0., .1, 1., 2., 3., 4.])
    reference = np.mean([weights(groups) @ np.abs(np.array(row)-y) for row in permutations(estimate)])
    measured = assignment(estimate, y, groups, 357)
    np.testing.assert_allclose(measured['expected'],reference,atol=2.e-15)
    assert measured['p'] >= 1/1001
