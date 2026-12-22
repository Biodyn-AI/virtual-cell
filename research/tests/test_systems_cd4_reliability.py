import numpy as np
from scripts import systems_cd4_reliability as m


def test_masks_disjoint_and_no_held_cd4_in_inputs():
    rng = np.random.default_rng(815)
    x = rng.integers(10,size=(3,128,6))
    y = rng.integers(12,size=(3,128))
    query = [rng.integers(10,size=(i+3,6)) for i in range(3)]
    order = m.partition(3)
    np.testing.assert_array_equal(np.sort(order,axis=1),np.tile(np.arange(128),(3,1)))
    for k in range(8):
        t = order[:,16*k:16*k+16]
        pos = np.arange(3)[:,None],t
        a,b,u = m.mask(x,y,query,order,k)
        altered = y.copy()
        altered[pos] += 500
        p,v,w = m.mask(x,altered,query,order,k)
        np.testing.assert_equal((a,b,u),(p,v,w))
        assert a.shape==(3,112,6) and b.shape==(3,112)
        np.testing.assert_equal(np.stack([z[:16] for z in u]),x[pos])
        np.testing.assert_equal([z[16:] for z in u],query)


def test_weight_check_shrinkage_and_restrictions():
    gram = np.stack([np.diag([.01,.02,.03]),np.diag([.05,.02,.03])])
    lab,person,joint,solo = m.weights(gram)
    expected = 1/(gram.mean(0).diagonal()+1.e-5)
    np.testing.assert_allclose(lab,expected/expected.sum())
    assert person[0,0]>person[1,0] and joint[2]==0 and solo[1]==0
    assert np.allclose(person.sum(1),1)
    assert np.allclose(m.attenuate(lab),lab*2/3+[1/3,0,0])


def test_centering_removes_block_effects_and_accounts_for_ties():
    y = np.arange(128).reshape(1,8,16)//2
    ranks = np.tile((np.arange(16)//2*2-7)/15,(1,8,1))
    predictions = np.stack([ranks+5,ranks*.5,ranks*0],axis=3)
    expected = np.outer([0,.5,1.],[0,.5,1.])*np.mean(ranks**2)
    np.testing.assert_allclose(m.moments(predictions,y)[0],expected,atol=1.e-13)


def test_boundary_optimum():
    gram = np.ones((1,3,3))*.01
    gram[0] += np.outer([0.,.1,.2],[0.,.1,.2])
    w = m.weights(gram)[0]
    assert w[0]>.998 and w[2]==0
