import numpy as np
import pytest
from scripts.repeat_live_mass import METHODS,project,forecasts,moments
from scripts.repeat_live_specific import augmented,forecasts as prior
from scripts.repeat_live_odds import SCENARIOS
from scripts.repeat_live_switch import memberships

def example():
    rng=np.random.default_rng(515)
    h=np.repeat(np.arange(24,48,2),9)
    f=np.tile(np.repeat([0,1,2],3),12)
    z=rng.uniform(.01,.36,(len(h),6))
    z[:,:2]=np.repeat(z[::3,:2],3,axis=0)
    birth=rng.integers(2,size=len(h))
    y=rng.integers(2,size=len(h)//2)
    return z,birth,h,f,y


def test_mass_and_minimum_shift_on_box():
    f=np.array([0,1,0,1,0,1,2,2,3,3])
    p=np.array([.1,.1,.4,.4,.9,.9,.3,.2,.1,.7])
    rate=np.array([.15,.85,0.,1.])
    q,err=project(p,f,rate)
    np.testing.assert_allclose(q,[0.,.625,0.,.925,.45,1.,0.,0.,1.,1.],atol=1.e-12)
    assert err<1.e-12


def test_original_scenarios_by_literal_duplication():
    z,b,h,f,y=example()
    n=len(y)
    z,b,h,f=z[:n],b[:n],h[:n],f[:n]
    m=z[:,[3,5]].mean(1)
    groups=memberships(b,m/(m+z[:,0]))
    values,weights,label,blocks=augmented(z,groups,y,f,SCENARIOS)
    design=(values[:,None,:]*weights[:,:,None]).reshape(len(label),-1)
    full=np.column_stack([design,label])
    image=np.empty_like(full)
    for k in np.unique(blocks):
        ok=blocks==k
        for clock in np.unique(h):
            # Rows of a recording retain the original hour order in each scenario.
            factor=SCENARIOS[k%4]
            copies=np.ones(n,dtype=int) if factor==1. else 1+(y==(factor>1.)).astype(int)
            early=h[f==k//4]
            clocks=np.repeat(early,copies[f==k//4])
            pick=np.flatnonzero(ok)[clocks==clock]
            image[pick]=full[pick].mean(0)
    wt=n/(len(np.unique(blocks))*np.bincount(blocks)[blocks])
    a,c=moments(z,groups,h,f,y,SCENARIOS)
    for part,gram in [(image,a),(full-image,c),(full,a+c)]:
        np.testing.assert_allclose(gram,part.T@(part*wt[:,None]),atol=1.e-12)


def test_separate_projections_and_original_solution():
    z,b,h,f,y=example()
    p,info=forecasts(z,b,h,f,y)
    old,_=prior(z,b,h,f,y)
    np.testing.assert_allclose(info['nested'],old[:,-1],atol=1.e-10,rtol=0.)
    assert METHODS[-1]=='mass_joint' and p.shape==(len(z)-len(y),11)
    assert p.min()>=0 and p.max()<=1 and info['maximum_gap']<1.e-6
    assert info['projection']<1.e-11
    for start in range(0,len(p),3):
        q=p[start:start+3]
        np.testing.assert_allclose(q[:,-1].mean(),q[:,METHODS.index('mass_uniform')],atol=1.e-12)
        np.testing.assert_allclose(q[:,METHODS.index('mass_fixed_total')].mean(),
                                   info['nested'][start:start+3].mean(),atol=1.e-12)


def test_permutations_and_other_query_images():
    z,b,h,f,y=example()
    n=len(y)
    p,_=forecasts(z,b,h,f,y)
    rng=np.random.default_rng(515)
    idx=np.r_[rng.permutation(n),n+rng.permutation(len(h)-n)]
    out,_=forecasts(z[idx],b[idx],h[idx],f[idx],y[idx[:n]])
    np.testing.assert_allclose(out,p[idx[n:]-n],atol=1.e-10)
    z[n+3:]*=.12
    b[n+3:]=1-b[n+3:]
    new,_=forecasts(z,b,h,f,y)
    np.testing.assert_allclose(new[:3],p[:3],rtol=0.,atol=1.e-12)


def test_empty_event_history_and_reject_bad_inputs():
    z,b,h,f,y=example()
    p,_=forecasts(z,b,h,f,y*0)
    assert np.isfinite(p).all()
    for bad in [y[:-1],np.r_[y,1],y*3]:
        with pytest.raises(ValueError):
            forecasts(z,b,h,f,bad)
    h[-1]=48
    with pytest.raises(ValueError):
        forecasts(z,b,h,f,y)
