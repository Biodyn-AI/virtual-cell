import numpy as np
import pytest

from scripts import repeat_five_multilevel as model
from scripts import repeat_five_orders as orders
from scripts import repeat_five_fusion as fusion
from scripts.repeat_five_pattern import BITS, ORDER


def sample(seed=2):
    rng=np.random.default_rng(seed)
    return rng.dirichlet(np.full(64,.05),(36,15)),rng.integers(0,64,15)


def test_both_earlier_sufficient_statistics_are_recovered():
    p,y=sample()
    split=model.moments(p,y)
    assert split.shape==(2,63,37,37)
    g=split.sum(0)
    ids=np.r_[:34,36]
    np.testing.assert_allclose(g[:,ids,:][:,:,ids],orders.moments(p[:34],y),atol=2.e-15)
    for k in range(1,7):
        np.testing.assert_allclose(split[:,ORDER[1:]==k].sum(1),fusion.moments(p,y)[0,:,k-1],atol=1.e-14)
    with pytest.raises(ValueError):model.moments(p,y+64)


def test_held_exclusion_and_correct_controls():
    g={k:model.moments(*sample(j)) for j,k in enumerate('abc')}
    weights=model.fit(g,'c')
    assert weights.shape==(7,2,63,36)
    g['c'][:]=np.nan
    np.testing.assert_array_equal(weights,model.fit(g,'c'))
    np.testing.assert_array_equal(weights[0,0],weights[0,1])
    assert not weights[4,:,:,34:].any() and not weights[5,:,:,26:34].any()
    assert weights[5,:,:,34:].any()
    for part in range(2):
        for j in [0,6,36,62]:
            gram=(g['a'][part,j]+g['b'][part,j])*.5
            np.testing.assert_allclose((gram[:-1,:-1]+.0001*np.eye(36))@weights[3,part,j],gram[:-1,-1],atol=1.e-13)
    with pytest.raises(ValueError):model.fit(g,'x')
    with pytest.raises(ValueError):model.fit({'c':g['c']},'c')


def test_collapsed_prediction_reconstructs_weak_control():
    p,y=sample()
    prior=orders.fit({'x':orders.moments(p[:34],y)},None)[3]
    w=model.fit({'x':model.moments(p,y)},None)
    w[0,:,:,:34]=prior
    w[0,:,:,34:]=0.
    q=model.predict(p,w)
    assert q.shape==(8,len(y),64) and q.min()>=0 and q.max()<=1
    np.testing.assert_allclose(q[0],orders.probability(p[:34],prior),atol=1.e-13)
    np.testing.assert_allclose(q.sum(2),1.,atol=1.e-13)
    np.testing.assert_allclose(q[-1]@BITS,q[-2]@BITS,atol=1.e-13)
    np.testing.assert_allclose(q[:,::-1],model.predict(p[:,::-1],w),atol=1.e-13)
    with pytest.raises(ValueError):model.predict(p,w[:-1])
    with pytest.raises(ValueError):model.moments(p[:35],y)


def test_penalty_on_subset_corrections_limits_variation():
    g={k:model.moments(*sample(j)) for j,k in enumerate('abc')}
    weights=model.fit(g,None)
    ids=ORDER[1:]==2
    variation=[np.linalg.norm(w[1,ids]-w[1,ids].mean(0)) for w in weights]
    assert variation[1]<variation[-1]<variation[2]
