import numpy as np
from scripts import live1131_fit as fit


def test_no_crossing_repeats_and_no_late_calibration():
    groups = np.repeat([0, 1, 2], 9)
    clock = np.tile(np.arange(3, 12), 3)
    train, query = fit.split(groups, clock, 1)
    assert train.sum() == 8
    assert query.sum() == 5
    assert not (groups[train] == 1).any()
    assert clock[train].max()+1 <= clock[query].min()


def test_directional_design_is_paired_and_ignores_outcomes():
    rng = np.random.default_rng(42)
    x, v = rng.normal(size=(11, 26)), rng.normal(size=(11, 5, 2))
    arr = fit.design(x, v, 'motion')
    assert arr.shape == (22, 31)
    np.testing.assert_array_equal(arr[::2, -5:], v[:, :, 0])
    np.testing.assert_array_equal(arr[1::2, -5:], v[:, :, 1])
    np.testing.assert_allclose(fit.offset(arr, 'motion').reshape(-1, 2), .25*(v[:, 2]+v[:, 3]))
    np.testing.assert_allclose(fit.offset(x, 'area'), -.4*x[:, 20])


def test_test_features_only_and_forecasts_bounded():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(120, 26))
    y = (rng.uniform(size=120) < .8).astype(float)
    p = fit.learn(x, y, x[:11], np.ones(120), 'link')
    assert 'model' in p
    for a in p.values():
        assert a.shape == (11,)
        assert np.all((0 <= a) & (a <= 1))


def test_source_and_local_each_get_half_the_mass():
    w = fit.weights(1000, 50)
    assert np.isclose(w[:1000].sum(), w[1000:].sum())
    assert np.isclose(w.mean(), 1)


def test_restricted_run_accepts_only_the_declared_wells(tmp_path):
    assert len(fit.expected(tmp_path, 'Colorado')) == 30
    (tmp_path/'restricted28').touch()
    roster = fit.expected(tmp_path, 'Colorado')
    assert len(roster) == 28 and 'E-06' not in roster and 'E-08' not in roster
    assert len(fit.expected(tmp_path, 'Turku')) == 12
