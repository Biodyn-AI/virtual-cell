import numpy as np
import pytest

from scripts.repeat_population_fit import calibrate


def test_equal_lab_weight_and_opposite_site_holds():
    grams = {'Xvir':np.tile([[1.,.1],[.1,1.]],(24,1,1)),
             'NIH':np.tile([[1.,.5],[.5,1.]],(17,1,1))}
    estimates = calibrate(['bias'],grams,.02)
    assert estimates['deploy']['bias'] == pytest.approx(.3/1.02)
    assert estimates['omit_NIH']['bias'] == pytest.approx(.1/1.02)
    assert estimates['omit_Xvir']['bias'] == pytest.approx(.5/1.02)
    with pytest.raises(ValueError):
        calibrate(['bias'],dict(grams,MGB=grams['Xvir']),.02)
    with pytest.raises(ValueError):
        calibrate(['bias'],dict(grams,Xvir=grams['Xvir'][:-1]),.02)
