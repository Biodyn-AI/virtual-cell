"""Small explicit all-cell matrices for the conditional visible marker kernel."""
import numpy as np
import pytest
from scipy.optimize import isotonic_regression
from scipy.stats import rankdata

from scripts import repeat_five_surprise as model
from scripts.repeat_five_tangent import predict
from scripts.repeat_surface_score import GRID, WIDTHS


def fixture():
    rng = np.random.default_rng(815)
    x = rng.integers(1, 15, size=(3, 10, 5)).astype(float)
    y = rng.integers(0, 40, size=(3, 6, 6)).astype(float)
    encoded = rng.normal(size=(3, 10, 64))
    values = tuple(rng.uniform(size=(3, 10, 10)) for _ in range(2))
    return x, encoded, y, *values


def gram(features, linear):
    # Literal all-by-all reference. Put the measured rows first.
    z = np.vstack([rows.reshape(-1, rows.shape[-1])
                   for rows in (features[:, :6], features[:, 6:])])
    z = np.column_stack((z / np.sqrt((z[:18]**2).sum()/18), np.ones(len(z))))
    z /= np.sqrt((z**2).sum(axis=1, keepdims=True))
    a = z @ z.T
    np.fill_diagonal(a, 1.)
    k = a.copy()
    if not linear:
        for _ in range(2):
            angle = np.arccos(a.clip(-1, 1))
            a = (np.sin(angle)+(np.pi-angle)*a)/np.pi
            k = a + k*(np.pi-angle)/np.pi
        k /= 3
    return k


def test_all_kernels_match_direct_augmented_system():
    x, learned, y, conditional, marginal = fixture()
    forecasts, gap = model.predict(x, learned, y, conditional, marginal)
    assert gap < 1e-9 and forecasts.shape == (3, 6, 4, 6, 64)
    old, _ = predict(x, learned, y)
    np.testing.assert_array_equal(forecasts[:, 0], old[:, 0])
    log = np.log1p(x)
    raw = np.concatenate(((log-log.mean(1,keepdims=True))/log.std(1,ddof=1,keepdims=True),
                          (rankdata(x,axis=1)-.5)/5-1,
                          (x[:,:,None] == x[:,None]).mean(axis=2)), axis=-1)
    rotated = np.concatenate([np.roll(z, 1, axis=1)
                              for z in (conditional[:,:6], conditional[:,6:])], axis=1)
    labels = (y[..., None] <= GRID[:-1]).reshape(18, -1).astype(float)
    ids = np.r_[np.repeat(np.arange(3), 6), np.repeat(np.arange(3), 4)]
    for i, (name, features, weight) in enumerate(zip(
            ('parent','joint','marginal','rotated','only','linear'),
            (conditional, conditional, marginal, rotated, conditional, conditional),
            (0., .25, .25, .25, 1., .25), strict=True)):
        assert model.MODES[i] == name
        linear = name == 'linear'
        k = (.5*(1-weight)*(gram(raw, linear)+gram(learned, linear)) +
             weight*gram(features, linear))
        k += .05 * (ids[:,None] == ids[None,:]) * (1+k)
        system = np.ones((19, 19))
        system[18, 18] = 0
        system[:18,:18] = k[:18,:18] + .75*np.eye(18)
        coeff = np.linalg.solve(system, np.vstack((labels, np.zeros(labels.shape[1]))))
        curves = (k[18:,:18] @ coeff[:18] + coeff[18]).reshape(-1, 64)
        expected = np.stack([isotonic_regression(z,weights=WIDTHS).x for z in curves]).clip(0,1)
        np.testing.assert_allclose(forecasts[:,i].reshape(-1,64),expected,rtol=0,atol=1e-10)


def test_constant_inputs_have_valid_predictions():
    x, learned, y, a, b = fixture()
    inputs = tuple(np.zeros_like(v) for v in (x,learned,y,a,b))
    p, gap = model.predict(x*0+1, *inputs[1:])
    assert np.isfinite(p).all() and gap < 1e-9
    np.testing.assert_allclose(p, 1., atol=1e-12)


@pytest.mark.parametrize('bad', range(5))
def test_invalid_features_cannot_reach_the_fit(bad):
    arrays = list(fixture())
    arrays[bad][0,0,0] = np.nan
    with pytest.raises(ValueError):
        model.predict(*arrays)
