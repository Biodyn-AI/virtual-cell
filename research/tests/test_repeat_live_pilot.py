import numpy as np
import pytest

from scripts.repeat_live_pilot import bank, blocks


def test_training_horizons_and_decisions():
    hours = np.repeat(np.r_[np.arange(2,46.5,.5),np.arange(48,72,2)],3)
    plans = list(blocks(hours,72))
    assert len(plans)==4
    indices = []
    for train,test in plans:
        assert hours[train].max()+2<=hours[test].min()
        assert len(hours[test])==3*6
        indices.extend(hours[test])
    np.testing.assert_array_equal(np.unique(indices),np.arange(24,72,2))
    with pytest.raises(ValueError):
        list(blocks(hours,48))


def test_short_pilot_can_be_used_without_outcome_at_issue():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500,30))
    x[:,9] = np.log(15.)
    x[:,10] = .02
    lag = rng.choice([-1,0,1,3],len(x))
    q=x[:18].copy()
    a=bank(x,lag,q,2)
    assert a.shape==(len(q),7)
    assert np.isfinite(a).all() and (a>=0).all() and (a<=1).all()
    np.testing.assert_array_equal(a[:,0],np.full(len(q),(lag>0).mean()))
    q[:,10] = .5
    b=bank(x,lag,q,2)
    assert (b[:,1]>a[:,1]).all()
