"""Direct small-grid checks for historical concentration bounds."""
from itertools import product
import numpy as np
import pytest
from scripts.repeat_live_concentration import Budget,bracket,margin,options


def packet(b,y,eligible):
    n=len(b)
    return Budget(b,np.asarray(y),np.zeros(n,int),np.full(n,36),eligible)


@pytest.mark.parametrize('fixed',[True,False])
def test_exhaustive_probability_grid(fixed):
    b=np.array([.1,.4,.7])
    vectors=np.array(list(product(np.arange(11)/10,repeat=3)))
    for labels in product([0,1],repeat=3):
        y=np.array(labels)
        budget=packet(b,y,np.ones(3,bool))
        for scale in [1.,1.5,2.,5.,np.inf]:
            valid=vectors[np.sum(vectors**2,axis=1)<=scale*(b@b)+1.e-12]
            if fixed:valid=valid[np.abs(valid.sum(1)-b.sum())<=1.e-12]
            score=budget.score(scale,fixed)
            assert score.shape==(1,2)
            assert score[0,0]<=np.min(np.mean((valid-y)**2,axis=1))+1.e-11
            assert np.allclose(score[:,0],score[:,1])
        np.testing.assert_allclose(budget.score(budget.saturation,fixed),budget.score(np.inf,fixed),atol=1.e-13)


def test_unit_matches_historical_formula():
    from scripts.repeat_live_bounds import oracles
    rng=np.random.default_rng(16)
    n=192
    f=np.repeat(np.arange(4),48)
    h=np.tile(np.repeat([36,38],24),4)
    b=rng.uniform(0.,.32,n)
    y=rng.binomial(1,.15,n)
    support=rng.binomial(1,.8,n).astype(bool)
    historical=oracles(b,y,support,f,h)
    old={1:'support_middle_fixed',2:'support_middle_free',3:'support_below_fixed',
         4:'support_below_free',5:'support_upper_fixed'}
    menu=list(options(b,support))
    assert len(menu)==len(set(k for k,_,_ in menu))==16
    for name,ids,fixed in menu:
        if name not in old.values():continue
        j=next(k for k,v in old.items() if v==name)
        wanted=np.mean((historical[:,j]-y).reshape(4,-1)**2,axis=1)
        np.testing.assert_allclose(Budget(b,y,f,h,ids).score(1.,fixed)[:,0],wanted,rtol=0.,atol=1.e-12)


def test_active_set_and_zero_energy_group():
    b=np.array([0.,0.,.10,.20])
    lag=np.array([1,-1,1,1])
    eligible=np.array([True,True,False,False])
    bag=packet(b,lag,eligible)
    assert bag.zero_events==1
    np.testing.assert_allclose(bag.score(1.e20,False),[[(1+.81+.64)/4,(1+.81+.64)/3]])
    np.testing.assert_allclose(bag.score(np.inf,False),[[(.81+.64)/4,(.81+.64)/3]])
    np.testing.assert_allclose(bag.score(np.inf,True),bag.score(1.,True))


def test_drop_interruptions_without_reoptimization():
    b=np.array([.4,.4,.4])
    bag=packet(b,[1,0,-1],np.ones(3,bool))
    np.testing.assert_allclose(bag.score(1.,True),[[(.36+.32)/3,(.36+.16)/2]])
    np.testing.assert_allclose(bag.score(np.inf,True),[[.02/3,.01/2]],atol=1.e-12)
    with pytest.raises(ValueError):bag.score(.999,True)


def test_strict_bracket_includes_equality_and_plateau():
    r=bracket(lambda x: min(1.,x-2),64.)
    assert 1.999999<r['fail']<2<r['pass']<2.000001 and r['status']=='bracket'
    r=bracket(lambda x:min(0.,x-3.)+max(0.,x-7.),20.)
    assert 2.999999<r['fail']<3. and 7.<r['pass']<7.000001
    assert bracket(lambda x:1.,2.)['status']=='unit'
    assert bracket(lambda x:-.002,4.)['status']=='impossible'
    assert bracket(lambda x:0.,4.)['status']=='uncertain'


def test_gate_requires_every_omission_and_interval():
    w=np.array([[.5,.5],[1.,0.],[0.,1.]])
    mass=np.array([98,1,1])
    anchor=np.array([.1,.2])
    lo=margin(anchor,w,mass,np.full(3,.19),np.array([.21,.12]))
    assert abs(lo-.01)<1.e-13
    failing=margin(anchor,w,mass,np.full(3,.19),np.array([.16,.12]))
    assert abs(failing+.04)<1.e-13
    assert margin(anchor,w,np.ones(3),np.full(3,.19),np.array([.4,.4]))<0


def test_independent_images_and_order():
    b=np.array([.05,.08,.2,.9,.01,.17,.42])
    s=np.array([0,0,1,0,0,1,1],bool)
    f=np.array([0,0,0,1,1,1,1])
    h=np.array([36,36,38,38,38,36,36])
    y=np.array([1,0,0,-1,1,0,1])
    order=np.array([1,0,5,4,3,6,2])
    original=Budget(b,y,f,h,s)
    shuffled=Budget(*(x[order] for x in (b,y,f,h,s)))
    for fixed in [True,False]:
        for scale in [1.,1.3,1.e6,np.inf]:
            np.testing.assert_allclose(original.score(scale,fixed),shuffled.score(scale,fixed),atol=1.e-12)
