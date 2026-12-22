import numpy as np
from scripts import systems_division_joint_limit as m


def test_compressed_matches_full_fit_including_tied_and_absent_events():
    s = np.array([0.,.1,.1,.2,.3,.4,.5,.5,.7,.8,.9])
    y = np.array([0.,1.,0.,0.,0.,1.,0.,1.,0.,0.,0.])
    idx = np.array([0,2,0,1,1,2,0,1,0,1,2])
    w = np.array([[.4,.1,.5],[1.,0.,0.],[0.,0.,1.],[.5,.5,0.]])
    mass,pos = m.compress(s,y,idx)
    assert mass.shape==(3,3)
    loss = m.best_loss(w@mass,w@pos)
    np.testing.assert_allclose(loss,[m.direct(s,y,idx,row) for row in w],atol=1.e-14)
    assert loss[1]==0.


def test_random_sparse_weights_and_two_inverse_order_blocks():
    rng = np.random.default_rng(42)
    idx = np.tile(np.arange(8),100)
    s = rng.integers(0,51,len(idx))
    y = (rng.random(len(idx))<.035).astype(float)
    w = rng.multinomial(8,[1/8]*8,25)/8.
    mass,pos = m.compress(s,y,idx)
    np.testing.assert_allclose(m.best_loss(w@mass,w@pos),
                               [m.direct(s,y,idx,row) for row in w],atol=1.e-14)
    assert abs(m.best_loss(np.ones((1,4)),np.array([[1.,0.,1.,0.]]))[0]-1.)<1.e-14


def test_irrelevant_zero_prefix_and_no_events():
    y = np.zeros(3)
    total,pos = m.compress(np.arange(3),y,np.array([0,1,1]))
    assert total.shape==(2,0)
    np.testing.assert_equal(m.best_loss(total,pos),np.zeros(2))
