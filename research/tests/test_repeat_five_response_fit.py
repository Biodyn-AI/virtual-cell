import numpy as np
import pytest

from scripts import repeat_five_response_fit as model
from scripts import repeat_five_contextual as prior
from scripts.repeat_five_pattern import BITS


def sample(seed=3):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(64,.1),(44,15)),rng.integers(0,64,15)


def test_parent_features_and_predictions():
    p,y = sample()
    g = model.moments(p,y)
    assert g.shape==(2,6,117,117)
    old = prior.moments(p[:36],y)
    np.testing.assert_allclose(model.reduce(g),old,atol=2.e-15)
    theta = prior.fit({'x':old},None)
    expanded = np.zeros((7,2,6,116))
    expanded[:,:,:,:92] = theta
    np.testing.assert_allclose(model.predict(p,expanded),prior.predict(p[:36],theta),rtol=0.,atol=2.e-13)


def test_matched_controls_exclude_every_unrelated_term():
    p,y = sample()
    g = model.moments(p,y)
    params = model.fit({'x':g},None)
    assert params.shape==(7,2,6,116)
    for k,target in enumerate([[92,98,99,100],[93,101,102,103],[94,104,105,106],[95],
                               [96,110,111,112],[97,113,114,115],[95,107,108,109]]):
        # A category threshold may be unreachable on a small synthetic panel.
        # Verify absence of forbidden weights, then the full equations on the allowed set.
        excluded = sorted(set(range(92,116))-set(target))
        assert not params[k][:,:,excluded].any()
        ids = np.r_[np.arange(92),target]
        rhs = g[0,0][ids,-1]
        normal = g[0,0][np.ix_(ids,ids)]+np.diag(np.where((ids<36)|((ids>=92)&(ids<98)),.0001,.0003))
        np.testing.assert_allclose(normal@params[k,0,0,ids],rhs,rtol=0.,atol=1.e-13)


def test_reproduction_on_identical_substitutions():
    p,y = sample()
    p[36:] = p[-1]
    bank = {'a':model.moments(p,y),'b':model.moments(*sample(8))}
    w = model.fit(bank,'b')
    bank['b'][:] = np.nan
    np.testing.assert_array_equal(w,model.fit(bank,'b'))
    q = model.predict(p,w)
    assert q.min()>=0 and q.shape==(8,len(y),64)
    np.testing.assert_allclose(q.sum(2),1.,atol=1.e-12)
    np.testing.assert_allclose(q[-1]@BITS,q[-2]@BITS,atol=1.e-12)
    for j in (0,1,2,4,5):
        np.testing.assert_allclose(q[-1],q[j],rtol=0.,atol=1.e-12)


def test_reject_invalid_held_site_and_operator():
    p,y = sample()
    with pytest.raises(ValueError):
        model.fit({'a':model.moments(p,y)},'x')
    with pytest.raises(ValueError):
        model.moments(p,y+64)
    with pytest.raises(ValueError):
        model.moments(p[1:],y)
    p[-1,0,0] = -1.e-5
    with pytest.raises(ValueError):
        model.moments(p,y)
