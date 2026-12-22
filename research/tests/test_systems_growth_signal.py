"""1003. Synthetic checks before accessing historical calibration data."""
from itertools import product
import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_t, multivariate_normal
from test_systems_growth_calibration import earlier
from scripts import systems_growth_signal as m
from scripts import systems_growth_signal_score as score


def test_context_masses_orientation_and_missing_neighbors():
    s = np.array([[60.,60.,60.,95.,95.,95.],[105.,105.,105.,65.,60.,75.],[100.,140.,100.,99.,100.,100.]])
    n = np.array([0,40,60])
    p = m.context(s,n,'full')
    assert p.shape==(3,16)
    np.testing.assert_array_equal(m.context(s[:,[3,4,5,0,1,2]],n,'full'),p)
    q = [.5,.5,.5,.4]
    naive = [np.prod([a if b else 1-a for a,b in zip(q,bits)]) for bits in product([0,1],repeat=4)]
    np.testing.assert_allclose(p[1],naive)
    assert p[-1,-1]==1 and p[0,8:].sum()==0
    for mode,k in [('pooled',1),('no_high',8),('no_support',8),('no_flank',8)]:
        assert m.context(s,n,mode).shape==(3,k)
    np.testing.assert_allclose(p.sum(1),1.)


def test_one_update_matches_explicit_outer_products():
    rng = np.random.default_rng(312)
    e = rng.normal(size=(64,10))
    e[-1] += 14.
    weights = rng.random(64)
    gate = rng.random((64,2))
    gate[:,1] = 0.
    mu,S = m.estimate(e,weights,gate,steps=1)
    for k in range(2):
        w = weights*(gate[:,k]+.015)
        w /= w.sum()
        start = np.average(e,weights=w,axis=0)
        K = np.eye(10)+sum(x*np.outer(v,v) for x,v in zip(w,e-start))
        d = np.array([r@np.linalg.solve(K,r) for r in e-start])
        w = w*15./(5.+d)
        target = np.average(e,weights=w,axis=0)
        np.testing.assert_allclose(mu[k],target)
        actual = np.eye(10)+sum(x*np.outer(v,v) for x,v in zip(w,e-target))
        np.testing.assert_allclose(S[k],actual)
    assert np.min(np.linalg.eigvalsh(S))>=1.


def test_integrate_joint_density_against_flat_prior():
    rng = np.random.default_rng(318)
    x = rng.normal(3.,1.,size=(1,10))
    b = rng.normal(size=(3,10))
    z = rng.normal(size=(3,10,10))
    s = z@z.transpose(0,2,1)+np.eye(10)
    gate = np.array([[.4,.6,0.]])
    for mode in ('full','gaussian'):
        y = m.predict(x,gate,b,s,mode)[0]
        dist = [multivariate_t(loc,cov,df=5.) if mode=='full' else multivariate_normal(loc,cov)
                for loc,cov in zip(b,s)]
        def density(t):
            return sum(w*f.pdf(x[0]-t) for w,f in zip(gate[0],dist))
        left = quad(density,-np.inf,y,epsabs=1.e-24)[0]
        right = quad(density,y,np.inf,epsabs=1.e-24)[0]
        assert abs(left/right-1.)<1.e-8
        shifted = m.predict(x+722.,gate,b,s,mode)[0]
        assert abs(shifted-y-722.)<1.e-10


def test_permutation_and_query_independence():
    rng = np.random.default_rng(543)
    x = rng.normal(size=(50,10))
    h = rng.random((50,8))
    gate = h/h.sum(1,keepdims=True)
    b,s = m.estimate(x[:30],np.ones(30),gate[:30])
    for mode in m.MODES:
        first = m.predict(x[30:],gate[30:],b,s,mode)
        single = m.predict(x[30:31,::-1],gate[30:31],b[:,::-1],s[:,::-1,::-1],mode)
        np.testing.assert_allclose(first[0],single[0],atol=1.e-11)


def test_registry():
    prev = earlier()+m.prior.src.prior.src.NAMES+m.prior.src.NAMES
    names,index,groups = m.prior.field(prev)
    new,pairs,contest = score.field(prev+m.NAMES)
    assert names==new[:len(names)] and len(names)==90422 and len(new)==94717
    assert new[-1]=='signal1003' and not (pairs[:-1]==len(prev)+9).any()
    np.testing.assert_array_equal(index,pairs[:len(index)])
    for k,g in groups.items():
        np.testing.assert_array_equal(contest['998_'+k],g)
    assert len(contest)==70
    assert [len(contest[k]) for k in ('all','singles','controls','matched','new_matched')]==[94716,434,45,3570,45]
    leaders = score.prior_winners(np.arange(32))
    assert leaders['winner992']==3 and leaders['winner988']==5 and len(leaders)==12
    assert 'previous988' not in leaders


def test_gate_veto():
    checks = ('all','matched','copula998',*m.NAMES[:-1])
    panels = {site+'_'+view:dict(groups={k:dict(worst_deletion=.01,ci={'0.975':[.01,.5]}) for k in checks})
              for site in ('FF','FG') for view in ('date','single','multiple')}
    assert score.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['all']['worst_deletion'] = 0.
    panels['FG_single']['groups']['no_bias1003']['ci']['0.975'][0] = 0.
    assert not score.decide(panels)['date']['all']
    assert not score.decide(panels)['single']['attribution']
