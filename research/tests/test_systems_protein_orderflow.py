"""Small exact checks for empirical protein order transfer."""
import numpy as np
from scripts import systems_protein_orderflow as m
from scripts import systems_protein_orderflow_score as score


def test_literal_order_table():
    rng = np.random.default_rng(42)
    y = rng.integers(0,5,(4,9,6))
    y[:,:,3] = 4
    states = rng.integers(0,5,(4,9))
    weights = rng.random((3,6,4,4))
    weights /= weights.sum(3,keepdims=True)
    gained = np.zeros((4,6,16,16))
    mass = np.zeros((4,16,16))
    for j in range(len(y)):
        for a,s in enumerate(states[j]):
            for b,t in enumerate(states[j]):
                gained[j,:,s,t] += np.sign(y[j,a]-y[j,b])/2
                mass[j,s,t] += 1
    expected = np.einsum('rmij,jmst->rmist',weights,gained)/(8+np.einsum('rmij,jst->rmist',weights,mass))
    observed = m.transfer(states,m.orders(y),weights)
    np.testing.assert_allclose(observed,expected,rtol=0.,atol=2e-15)
    np.testing.assert_allclose(observed+observed.swapaxes(-1,-2),0.,atol=1.e-14)
    assert np.all(observed[:,3]==0)


def test_separate_population_effects_and_additive_null():
    rng = np.random.default_rng(47)
    r = np.full(16,1/16)
    q = rng.dirichlet(np.ones(16),size=3)
    f = rng.normal(size=(3,6,3,16))
    h = f[...,None]-f[...,None,:]
    a,b = m.split(h,r,q)
    np.testing.assert_allclose(a,f-f.mean(-1,keepdims=True),atol=2e-15)
    np.testing.assert_allclose(b,0,atol=1.e-14)
    h = rng.random((3,6,3,16,16))
    h -= h.swapaxes(-1,-2).copy()
    a,b = m.split(h,r,q)
    expected = np.einsum('rmist,it->rmis',h,q)
    np.testing.assert_allclose(a+b/12-np.einsum('rmist,it->rmis',a[...,None,:],q),expected,atol=1e-14)
    np.testing.assert_allclose(m.split(h,r,np.tile(r,(3,1)))[1],0.,atol=1e-14)


def test_sender_exclusion_and_population_invariance():
    rng = np.random.default_rng(123)
    x = [rng.integers(0,7,(128+n,5)) for n in (54,57,51)]
    y = rng.integers(0,5,(3,128,6))
    w = m.transfer_weights(x,y)
    np.testing.assert_array_equal(w[0],np.tile(np.eye(3),(6,1,1)))
    np.testing.assert_allclose(w.sum(-1),1)
    assert not np.diagonal(w[1:],axis1=-2,axis2=-1).any()
    probes = rng.random((162,6))
    z = m.features(x,y,probes)
    assert z.shape==(24,162,6) and np.isfinite(z).all()
    for block in np.split(z,[54,111],axis=1):
        np.testing.assert_allclose(block.mean(1),0.,atol=1.e-12)
    mod = y.copy()
    mod[0] = 0
    z2 = m.features(x,mod,probes)
    np.testing.assert_allclose(z[4:8,:54],z2[4:8,:54],atol=1.e-14)


def test_controls():
    choices = {k:(ids[:n].tolist(),ids[n:].tolist()) for k,ids,n in m.selections()}
    assert list(choices)==list(m.MODES)
    assert choices['no_direct'][0]==list(range(215))
    assert choices['no_order'][1]==list(range(215,285))
    assert choices['additive'][1][-6:]==[286,287,290,291,294,295]
    assert choices['displaced'][1][-12:]==list(range(298,310))
    assert choices['no_match'][1][-8:]==list(range(286,294))

def test_field_and_no_qualification_on_a_single_site():
    methods = [*m.prior.PUBLIC,*m.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(313-len(methods))]
    labels,_,groups = score.fields(methods+m.NAMES)
    assert len(labels)==156332 and labels[313]=='orderflow991'
    assert len(groups['previous'])==146797 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*322
    assert len(groups['full'])==len(labels)-1
    assert all(313 not in g for g in groups.values())
    def fake(value):
        return dict(gain=value,omissions=[value],absolute={size:{'97.5':[value-.1,value+.1]} for size in (16384,65536)})
    rows = {site:{k:fake(0.) for k in m.REQUIRED} for site in m.prior.SITES}
    for index in (0,1):
        site = m.prior.SITES[index]
        rows[site] = {k:fake(.2) for k in m.REQUIRED}
        assert score.decision(rows)['qualifies']==bool(index)
    rows[m.prior.SITES[2]]['full'] = fake(-.5)
    assert not score.decision(rows)['qualifies']
