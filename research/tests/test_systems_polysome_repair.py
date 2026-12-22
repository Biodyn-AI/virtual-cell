import numpy as np
import pytest
from scripts import systems_polysome_repair as m


def test_new_comparison_and_earlier_field():
    names, spec, fields = m.roster()
    assert len(names) == len(set(names)) == 3578
    assert len(spec) == len(names)-1
    assert len(fields['prior']) == 2625
    assert len(fields['separate']) == 48 + 3*48*47//2
    assert len(fields['calibrated']) == 6 + 3*6*5//2


def test_no_query_outcomes():
    rng = np.random.default_rng(42)
    groups = np.arange(600) % 4
    idx = m.controls(groups)
    assert idx.sum() == 512
    a = rng.normal(size=(600, 2, 42))
    y = rng.normal(size=(600, 2))
    base, selected = m.forecast(a, y, groups, idx)
    y[~idx] = np.nan
    altered, after = m.forecast(a, y, groups, idx)
    np.testing.assert_array_equal(base, altered)
    assert after == selected
    y[idx & (groups == 3)] = 500.
    other, _ = m.forecast(a, y, groups, idx)
    np.testing.assert_array_equal(other[groups[~idx] != 3], base[groups[~idx] != 3])
    with pytest.raises(ValueError):
        m.controls(np.arange(20) % 4)


@pytest.mark.parametrize('square', [False, True])
def test_constant_and_known_coefficients(square):
    rng = np.random.default_rng(850)
    x = rng.normal(size=(300, 2))
    y = x[:, 0] + .25
    pred = m.calibrate(x, y, x[:20], square)
    np.testing.assert_allclose(pred, y[:20], atol=1e-6)
    np.testing.assert_allclose(m.calibrate(x*0, y*0, x[:10]*0, square), 0.)


def test_control_selection_minimizes_absolute_error():
    x = np.random.default_rng(4).normal(size=(12, 42))
    y = x[:, 0]*.25 + .75*x[:, 6]
    j = m.select(x, y)
    assert m.roster()[1][j] == (0, 6, .25)


def test_all_rival_indices_work_in_841_resampling():
    names, _, fields = m.roster()
    sums = np.ones((3, len(names)))
    counts = np.full(3, 10)
    rows = m.scoring.contrasts(names, fields, m.NOM, ['1','2','X'], counts, sums, 32)
    assert rows['all']['gain'] == 0.
    assert rows['calibrated']['best'] == 'panel_squared'
