import numpy as np
import pytest
from scripts import systems_cd4_reconcile as m


def test_all_scale_controls_from_frozen_neural_channels():
    rng = np.random.default_rng(7)
    terms = rng.uniform(size=(48,5,3))
    old = rng.uniform(size=48)
    fitted = rng.uniform(size=(48,3))
    x,z = m.base.channels(terms,old,'full')
    for mode in m.MODES:
        raw,cross = m.channels(terms,old,fitted,mode)
        if mode=='replace':
            np.testing.assert_equal(raw[:,0],fitted[:,-1]-.5)
            np.testing.assert_equal(raw[:,1:],x[:,1:])
            np.testing.assert_allclose(cross[:,1],x[:,2]*(fitted[:,-1]-old))
            continue
        np.testing.assert_equal(raw[:,:3],x)
        np.testing.assert_equal(cross[:,:2],z)
        if mode=='absent':
            assert raw.shape==(48,3) and cross.shape==(48,2)
            continue
        adapted = fitted[:,{'single':0,'rotated':1}.get(mode,2)]
        np.testing.assert_equal(raw[:,3],adapted-.5)
        if mode=='rank':
            assert cross.shape==(48,2)
        else:
            change = adapted-terms[:,-1,0]
            np.testing.assert_allclose(cross[:,2],change*x[:,2])
            np.testing.assert_allclose(cross[:,3],change*(terms[:,-1,0]-old))
            np.testing.assert_allclose(cross[:,4],change*(x[:,0]-x[:,1]))
            np.testing.assert_allclose(cross[:,5],change*abs(change))


def test_training_rejects_receiving_labels():
    for j in range(3):
        train,test = m.previous.split(j)
        with pytest.raises(ValueError):
            m.learn({},train,test,{s:0 for s in train+test})
