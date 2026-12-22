import numpy as np
from scripts import systems_division_axes_blend as blend


def test_disagreement_and_signed_effect_match_cell_level_calculation():
    rng = np.random.default_rng(128)
    a,b = rng.uniform(size=(2,6,40))
    y = rng.integers(2,size=a.shape)
    losses = [np.mean((p-y)**2,axis=1) for p in (a,b,(a+b)*.5)]
    parts = blend.decompose(*losses)
    np.testing.assert_allclose(parts['disagreement'],np.mean((a-b)**2,axis=1))
    np.testing.assert_allclose(parts['slope'],2*np.mean((a-y)*(b-a),axis=1))
    np.testing.assert_allclose(parts['gain'],parts['difference']+parts['diversity'])


def test_positive_slope_means_every_weight_is_harmful():
    parts = blend.decompose(np.array([.01]),np.array([.16]),np.array([.0625]))
    assert parts['slope'][0]>0
    assert parts['gain'][0]<0
