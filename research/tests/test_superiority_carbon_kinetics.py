from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from superiority_carbon_kinetics import transit, distribution, extrapolators


def test_equal_and_unequal_rates_are_positive_and_mass_conserving():
    for k in (.1, 1, 2):
        weights=transit(np.array([0.,.1,1,6,24]), 1, k)
        assert np.all(weights >= -1e-14)
        np.testing.assert_allclose(weights.sum(1),1)
        np.testing.assert_array_equal(weights[0],[1,0,0])


def test_stationary_distribution_is_a_valid_forecast():
    times=np.array([0.,1.,3.,6.])
    y=np.tile([1.,0,0],(4,1))
    forecasts=extrapolators(times,y,24)
    for pred in forecasts.values():
        np.testing.assert_allclose(pred.sum(),1,atol=1e-10)
        assert pred.min() >= 0
    np.testing.assert_allclose(forecasts['two_stage'],y[0],atol=1e-5)


def test_projection_and_bar_reconstruction():
    from superiority_carbon_kinetics import bar_fractions
    np.testing.assert_allclose(distribution([-.1,.5,.5]),[0,.5,.5])
    # Bottom half is unlabeled, top half is orange (M+2).
    image=np.zeros((80,10,3),dtype=np.uint8)
    image[:40]=[255,160,20]
    colors=np.array([[0,0,0],[255,255,0],[255,160,20]])
    np.testing.assert_allclose(bar_fractions(image,5,0,80,colors,0),[.5,0,.5],atol=.02)
