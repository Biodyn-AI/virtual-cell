import numpy as np
import pytest
from scipy.sparse import csc_matrix

from scripts.protein1107 import MARKERS
from scripts.protein1116_prepare import antibodies, blocks, select


def test_antibody_mapping_skips_same_named_genes_and_rejects_mismatch():
    rows = [(m, m + '_TotalSeqC', 'Antibody Capture') for m in MARKERS]
    rows.insert(0, ('CD14', 'CD14', 'Gene Expression'))
    assert antibodies(rows) == list(range(1, 12))
    with pytest.raises(ValueError):
        antibodies(rows + [rows[1]])
    with pytest.raises(ValueError):
        antibodies(rows[:-1] + [('CD45RA', 'CD14', 'Antibody Capture')])


def test_droplet_filter_ignores_all_antibodies():
    rows = [('x', 'x', 'Gene Expression')] * 200 + [('x', 'x', 'Antibody Capture')]
    raw = np.ones((201, 4), dtype=int)
    raw[0] = [301, 300, 999, 301]
    raw[1, 2] = 0
    raw[-1, 1:3] = 1000000
    assert select(csc_matrix(raw), rows, True).tolist() == [0, 3]
    assert select(csc_matrix(raw), rows, False).tolist() == [0, 1, 2, 3]


def test_disjoint_draws_and_incomplete_capture():
    draws = blocks(np.arange(3600), 0, 1)
    assert draws.shape == (4, 896)
    assert len(set(draws.flatten())) == 3584
    np.testing.assert_array_equal(draws, blocks(np.arange(3600), 0, 1))
    assert blocks(np.arange(895), 1, 1).shape == (0, 896)


def test_nearest_ties_are_invariant_to_reference_order():
    from scripts.protein1116 import local_methods
    y = np.arange(64)[:, None] * np.ones((1, 6))
    x, query = np.zeros((64, 5)), np.zeros((3, 5))
    methods = local_methods(x, y, query)
    np.testing.assert_allclose(methods['knn8'], np.mean(y, axis=0)[None] * np.ones((3, 1)))


def test_reference_does_not_change_expression_only_estimator():
    from scripts.protein1116 import design
    rng = np.random.default_rng(42)
    ref = rng.poisson(1.0, size=(128, 11))
    visible = rng.poisson(2.0, size=(64, 5))
    neural = rng.uniform(size=(5, 64, 6))
    first = design(ref, visible, neural, False)
    ref[:, 5:] = rng.poisson(3.0, size=(128, 6))
    second = design(ref, visible, neural, False)
    assert np.array_equal(first['visible'], second['visible'])
    assert not np.array_equal(first['local'], second['local'])
    with pytest.raises(ValueError):
        design(ref, np.ones((64, 6)), neural, False)


def test_local_features_exclude_neural_forecasts():
    from scripts.protein1116 import design
    rng = np.random.default_rng(26)
    ref = rng.poisson(1., size=(128, 11))
    visible = rng.poisson(1., size=(5, 5))
    neural = rng.uniform(size=(5, 5, 6))
    view = design(ref, visible, neural, False)
    shifted = design(ref, visible, neural + .1, False)
    assert np.array_equal(view['local'], shifted['local'])
    assert not np.array_equal(view['full'], shifted['full'])


def test_field_expands_all_continuous_grid_mixtures_without_candidate():
    from scripts.protein1116_score import field
    from scripts.repeat_percentile_score import percentile
    rng = np.random.default_rng(42)
    raw = rng.poisson(.7, size=(128, 6))
    pred = rng.uniform(size=(3, 128, 6))
    names, losses = field(['a', 'b', 'corrected1116'], pred, raw)
    assert names[:2] == ['a', 'b'] and names[-1] == 'corrected1116' and len(names) == 12
    y = percentile(raw)
    for i, t in enumerate(np.arange(.1, 1, .1), 2):
        explicit = t * pred[0] + (1 - t) * pred[1]
        np.testing.assert_allclose(losses[i], ((explicit - y) ** 2).mean(0))


def test_omissions_reselect_winner_and_reweight_captures():
    from scripts.protein1116_score import summarize
    names = ['a', 'b', 'corrected1116']
    losses = np.repeat(np.array([[.09, .1, .08], [.09, .08, .08], [.06, .12, .09]])[:, :, None], 6, 2)
    report = summarize(names, losses)
    assert report['best'] == 'a'
    assert report['best_error'] == pytest.approx(.08)
    assert report['candidate_error'] == pytest.approx(.25 / 3)
    assert report['omission_gain_range'][0] < 0 < report['omission_gain_range'][1]


def test_each_local_fold_is_held_exactly_once():
    from scripts.protein1116_local import split
    held = []
    for fold in range(4):
        rows, left = split(fold, 1)
        assert not set(rows) & set(left)
        assert len(rows) == 128 and len(set(rows)) == 96
        held.extend(left)
    assert sorted(held) == list(range(128))


def test_hierarchical_fit_matches_explicit_joint_ridge():
    from scripts.protein1116_local import solve
    rng = np.random.default_rng(42)
    x = rng.normal(size=(10, 6, 3))
    y = rng.normal(size=(10, 6))
    joint = np.zeros((10, 6, 21))
    joint[:, :, :3] = x
    for j in range(6):
        joint[:, j, 3*(j+1):3*(j+2)] = x[:, j]
    matrix = joint.reshape(60, -1)
    explicit = np.linalg.solve(matrix.T @ matrix + np.diag([1.]*3 + [4.]*18), matrix.T @ y.ravel())
    np.testing.assert_allclose(solve(x, y), explicit[:3] + explicit[3:].reshape(6, 3))


def test_control_sets_require_both_branches_and_omit_reconstruction_candidates():
    from scripts.protein1116_check import selector
    names = ['ridge', 'boost', 'all1076', '10% boost + 90% ridge', '50% ridge + 50% all1076',
             '90% all1076 + 10% boost', 'corrected1116', 'local1116']
    assert selector(names, {'ridge', 'boost'}) == [0, 1, 3]


def test_best_shared_rival_reselected_for_every_capture_omission():
    from scripts.protein1116_check import gains
    rows = np.array([[.2, .5, .15, .16], [.5, .2, .15, .16]])
    summary = gains(['a', 'b', 'x', 'y'], rows, [0, 1], -2)
    assert summary['gain'] == pytest.approx(100 * (1 - .15 / .35))
    assert summary['omission_range'] == pytest.approx([25, 25])
