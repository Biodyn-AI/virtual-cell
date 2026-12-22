"""Numerical and mechanism checks for the one-day, measured-RNA diagnostic."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from vhcell.systems_translation import (Clocks, alternatives, bridge, conditional,
                                        adaptive, scrambled, simple_controls)


def clocks():
    return Clocks(np.array([4., 20., 60., 10.]), np.array([4*np.log(2),100.,350.,50.]),
                  np.array([30.,400.,1200.,1440.]), np.array([1.,0.,4.,.1]))


def test_normalized_two_step_equal_rates_and_endpoints():
    c=clocks()
    s=np.array([0.,3.,100.,360.])
    profile=bridge(c,s,360.)
    assert profile.shape==(4,4)
    np.testing.assert_array_equal(profile[0],0.)
    np.testing.assert_array_equal(profile[-1],1.)
    np.testing.assert_allclose(profile[:,0],1.-(1.+s/4)*np.exp(-s/4),atol=1e-14)
    assert np.all(np.diff(profile,axis=0)>=0)
    perturbed=replace(c,rna=c.rna*(1.+1e-11))
    np.testing.assert_allclose(bridge(perturbed,s,360.),profile,atol=1e-10)


def solve_states(c,z,length):
    # Independent state-space solution. Normalize the RNA endpoint by a matrix exponential.
    a,b=1/c.delay,np.log(2)/c.rna
    end=np.array([expm(length*np.array([[-x,0,x],[y,-y,0],[0,0,0]]))[1,2]
                  for x,y in zip(a,b)])
    k=np.log(2)/(c.protein*np.array([.5,1.,2.])[:,None])
    def slope(t,state):
        precursor,mature,*protein=state.reshape(8,len(z))
        m=np.exp2(z*mature/end)
        raw=np.stack([m,2*m/(1+m)])
        demand=raw@c.demand/c.demand.sum()
        production=raw/np.sqrt(demand[:,None])
        dprotein=(production[:,None]-np.array(protein).reshape(2,3,len(z)))*k
        return np.r_[a*(1-precursor),b*(precursor-mature),dprotein.ravel()]
    initial=np.r_[np.zeros(2*len(z)),np.ones(6*len(z))]
    sol=solve_ivp(slope,(0,length),initial,method='DOP853',atol=1e-12,rtol=1e-11)
    assert sol.success
    return np.log2(sol.y[2*len(z):,-1].reshape(2,3,len(z)))


def test_integrals_match_independent_dynamic_states_and_median():
    c=clocks()
    z=np.array([1.2,-2.1,0.,.04])
    oracle=np.stack([solve_states(c,z,length) for length in (1440.,720.,360.)])
    weighted=np.repeat(oracle,[1,2,1],axis=2)
    actual=conditional(z,c)
    np.testing.assert_allclose(actual['translation'],weighted.mean((0,1,2)),atol=1e-10)
    np.testing.assert_allclose(actual['median'],np.median(weighted,axis=(0,1,2)),atol=1e-10)
    np.testing.assert_allclose(actual['single'],oracle[:,:,1].mean((0,1)),atol=1e-10)
    np.testing.assert_allclose(actual['mid'],weighted[1].mean((0,1)),atol=1e-10)
    np.testing.assert_allclose(actual['occupied'],weighted[:,1].mean((0,1)),atol=1e-10)
    np.testing.assert_allclose(adaptive(z,c),actual['translation'],atol=1e-10)


def test_occupancy_mass_and_clock_limits():
    c=clocks()
    z=np.repeat(np.log2(3),4)
    fixed=replace(c,delay=np.full(4,4.),rna=np.full(4,30.))
    out=conditional(z,fixed)
    np.testing.assert_allclose(out['fixed_pool'],0.,atol=1e-12)
    assert np.all(out['occupied']<out['linear'])
    assert np.all(out['no_pool']>out['translation'])
    assert np.all(np.diff(out['translation'])<0.)
    step=simple_controls(z,c)
    np.testing.assert_allclose(step['step'],np.log2(1+2*(1-2**(-1440/c.protein))))
    np.testing.assert_allclose(step['step_occupied'],np.log2(1+.5*(1-2**(-1440/c.protein))))
    np.testing.assert_allclose(step['rna_0005'],.005*z)


def masks():
    return dict(modeled=np.array([True,True,False,False]),span_known=np.ones(4,bool),
                rna_measured=np.ones(4,bool),protein_measured=np.ones(4,bool))


def test_missing_rna_neutral_demand_and_whole_site_masks():
    c=clocks()
    z=np.array([.2,-.4,np.nan,.3])
    out=alternatives(z,c,masks(),96)
    assert len(out)==51 and list(out)[-1]=='translation'
    assert all(v.shape==(4,) and np.isfinite(v).all() and v[2]==0 for v in out.values())
    np.testing.assert_allclose(out['translation'],np.where(np.isnan(z),0.,conditional(np.nan_to_num(z),c)['translation']),atol=1e-9)
    within=Clocks(np.r_[c.delay[:2],10.,10.],np.r_[c.rna[:2],240.,240.],
                  np.r_[c.protein[:2],1440.,1440.],c.demand)
    expected=conditional(np.nan_to_num(z),within)['translation']
    np.testing.assert_allclose(out['translation_within_clocks'],np.where(np.isnan(z),0.,expected),atol=1e-9)
    assert max(np.max(abs(v)) for v in alternatives(np.zeros(4),c,masks(),80).values())<1e-14
    assert np.allclose(out['translation_quarter'],out['translation']/4)


def test_shuffle_groups_and_defaults():
    c=clocks()
    meta=masks()
    new=scrambled(c,meta)
    assert np.array_equal(new.demand,c.demand)
    for indices in ([0,1],[2,3]):
        assert set(zip(c.delay[indices],c.rna[indices],c.protein[indices]))==set(
            zip(new.delay[indices],new.rna[indices],new.protein[indices]))
    meta['modeled'][:]=True
    out=alternatives(np.arange(4,dtype=float),c,meta,96)
    np.testing.assert_allclose(out['translation_within'],out['translation'])


@pytest.mark.parametrize('bad',[np.zeros(4),np.full(4,np.inf),np.ones(3)])
def test_bad_clocks(bad):
    with pytest.raises(ValueError):
        conditional(np.ones(4),replace(clocks(),protein=bad))
    with pytest.raises(ValueError):
        conditional(np.ones(4),replace(clocks(),demand=bad))
