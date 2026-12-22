"""One score per grid, without treating dose positions as independent observations."""
import numpy as np
import pytest

from scripts import repeat_nci_surface_score as score


def test_mix_before_absolute_value_and_average_within_grid():
    rng = np.random.default_rng(411)
    y = rng.normal(size=(11,8))
    bank = dict(lo=y-1., hi=y+1., third=y*2., chosen=y+.1)
    names, loss = score.losses(bank,y)
    assert names == ['lo','hi','third','lo+hi','lo+third','hi+third',
                     '25:lo+hi','25:lo+third','25:hi+third',
                     '75:lo+hi','75:lo+third','75:hi+third','chosen']
    assert loss.shape == (11,8,13)
    np.testing.assert_allclose(loss[:,:,3], 0., atol=1e-14)
    np.testing.assert_allclose(loss[:,:,6], .5)
    np.testing.assert_allclose(loss[:,:,-1], .1)
    np.testing.assert_allclose(loss.mean(1)[:,2],np.abs(y).mean(1))
    score.audit(bank,y,names,loss)
    loss[5,3,7] += .2
    with pytest.raises(ValueError):
        score.audit(bank,y,names,loss)


def test_invalid_banks():
    x = np.zeros((2,8))
    for other in (x[:1], x[:,:7], x+np.nan):
        with pytest.raises(ValueError):
            score.losses({'a':x,'b':other},x)
    with pytest.raises(ValueError):
        score.losses({'a+b':x,'c':x},x)
