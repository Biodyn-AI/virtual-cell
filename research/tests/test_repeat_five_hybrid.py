import numpy as np
import pytest
from scripts.repeat_five_hybrid import (
    METHODS, PUBLIC, solve, fits, menus, extend, historical_bank,
)


def test_one_parameter_matches_exhaustive_search():
    h = np.array([1.,2.,.5])[:,None,None]
    b = np.array([-.3,.4,.7])[:,None]
    grid = np.linspace(-1.,2.,60001)
    costs = (grid[None,:]-b/h[:,:,0])**2*h[:,:,0]
    for strength in [0.,.5,1.]:
        w,record = solve(h,b,strength)
        objective = (1-strength)*costs.mean(0)+strength*costs.max(0)
        assert abs(w[0]-grid[np.argmin(objective)])<=5.1e-5
        assert -1.e-12<=record['gap']<=1.e-9
        assert record['upper']<=objective.min()+1.e-9
        np.testing.assert_allclose(sum(record['weights']),1.,atol=1.e-12)


def test_zero_regret_and_symmetric_compromise():
    h = np.repeat(np.eye(2)[None],3,0)
    w,record = solve(h,np.ones((3,2)),1.)
    np.testing.assert_allclose(w,1.)
    assert record['upper']<1.e-15
    w,record = solve(h,np.array([[-1.,0.],[1.,0.],[0.,0.]]),.5)
    np.testing.assert_allclose(w,0.,atol=1.e-10)
    np.testing.assert_allclose(record['upper'],5./6.)
    with pytest.raises(ValueError):
        solve(h,np.zeros((3,2)),1.5)


def test_added_columns_use_only_observable_predictions():
    original = np.zeros((8,6,101))
    original[:,:,:95] = .125
    original[:,:,95:] = np.nan
    predictions = np.arange(11)[:,None,None]*np.ones((11,8,6))*.04
    out = extend(original,predictions)
    assert out.shape==(8,6,102)
    np.testing.assert_array_equal(out[:,:,0:95],.125)
    np.testing.assert_allclose(out[1,3,95:],.04*np.array([3,7,8,9,10,2,6])-.5)
    assert len(set(PUBLIC))==11


def test_controls_and_omissions_exclude_all_held_statistics():
    rng = np.random.default_rng(42)
    grams = {}
    for site in 'ABC':
        rows = rng.normal(size=(240,103))*.03
        grams[site] = rows.T@rows/len(rows)
    coefficients,checks = fits(grams,'C')
    other,_ = fits({**grams,'C':np.full((103,103),np.nan)},'C')
    assert tuple(coefficients)==METHODS and len(coefficients)==9
    for name,(indices,strength) in menus().items():
        np.testing.assert_array_equal(coefficients[name],other[name])
        np.testing.assert_array_equal(np.flatnonzero(coefficients[name]),indices)
        assert checks[name]['gap']<1.e-9
    assert len(menus()[METHODS[-1]][0])==100
    with pytest.raises(ValueError):
        fits(grams,'D')


def test_previous_nominee_can_never_enter_its_expanded_challengers():
    names=['source','compound','public','other']
    forecasts=np.arange(4*6*8).reshape(4,8,6)
    ordered=historical_bank(names,forecasts,'compound')
    assert list(ordered)==['source','public','other','compound']
    np.testing.assert_array_equal(ordered['compound'],forecasts[1])
    with pytest.raises(ValueError):
        historical_bank(names+['source'],forecasts,'compound')
