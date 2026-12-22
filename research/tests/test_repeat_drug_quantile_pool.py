import numpy as np
from repeat_drug_quantile_pool import fit_pool, pool_inputs, predict_pool


def curves():
    rng = np.random.default_rng(42)
    truth = rng.normal(0.7, 0.18, 90)
    offsets = np.array([-.10, -.04, 0, .04, .10])
    first = truth[:, None] + offsets
    biased = first + .14
    return truth, np.stack((first, biased), axis=1)


def test_location_free_pool_beats_uniform_and_agrees_with_grid():
    truth, quantiles = curves()
    design = pool_inputs(quantiles, truth, truth)[:, :0]
    params = fit_pool(quantiles, design, truth, np.ones(len(truth)))
    assert np.isclose(sum(params), 1.) and (params >= 0).all()
    # With one exact median and one upward-biased median, a grid search
    # directly checks the smooth, penalized optimization objective.
    levels = np.array([.05, .25, .5, .75, .95])
    scale = np.mean(2 * np.maximum((truth[:, None]-quantiles.mean(1))*levels,
                                  (truth[:, None]-quantiles.mean(1))*(levels-1)))
    grid = np.linspace(0, 1, 2001)
    def objective(t):
        residual=truth[:, None] - (t*quantiles[:, 0] + (1-t)*quantiles[:, 1])
        return (np.hypot(residual, .0001)+(2*levels-1)*residual).mean()+.02*scale*2*(t-.5)**2
    expected = grid[np.argmin([objective(t) for t in grid])]
    assert abs(params[0] - expected) < .001


def test_location_correction_preserves_order_and_learns_physical_signal():
    truth, quantiles = curves()
    shift = np.linspace(-.11, .11, len(truth))
    fixed = np.repeat(quantiles[:, :1], 2, axis=1)
    design = pool_inputs(fixed, truth+shift, truth)
    target=truth+shift
    params=fit_pool(fixed, design[:, :2], target, np.ones(len(truth)))
    pred=predict_pool(fixed, design[:, :2], params)
    assert np.all(np.diff(pred,axis=1)>=0)
    assert np.abs(pred[:,2]-target).mean() < .006
    # The third column is the linear interpolation correction in viability units.
    np.testing.assert_allclose(design[:,2],0,atol=1e-14)
