import numpy as np
from scripts.transfer1084 import profiles, bank, channel, aggregate


def test_no_missing_zero_fill():
    a=np.ones((4,16))
    a[1,3]=-1
    a[2,14]=np.nan
    a[3,10:]=0
    valid,x,y=profiles(a)
    np.testing.assert_equal(valid,[True,False,False,False])
    np.testing.assert_allclose(x[0,-1],6/7)
    np.testing.assert_allclose(y[0],np.full(6,1/7))


def test_ids_and_no_all_channel():
    assert channel('Lactate C12 PARENT')==0
    assert channel('Malate-13C04')==8
    assert channel('citrate-13C6')==15
    assert channel('Citrate C13-label-1')==10
    assert channel('citrate-ALL') is None
    assert channel('isocitrate-13C0') is None


def test_balanced_and_mass():
    rng=np.random.default_rng(1084)
    _,x,y=profiles(rng.uniform(size=(26,16)))
    pred=bank(x[:20],y[:20],np.ones(20)/20,x[20:])
    for v in pred.values():
        np.testing.assert_allclose(v.sum(1),x[20:,-1])
        assert v.min()>=0
    np.testing.assert_allclose(aggregate(np.array([[0],[4],[5]]),np.array(['A','A','B'])),[3.5])
