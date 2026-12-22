import numpy as np
from scipy.integrate import solve_ivp
import pytest

from vhcell.systems_ribosome_transit import Cell, MODES, simulate


def small():
    return Cell(length=np.array([120.,375.,740.,1150.]),loading=np.array([13.,3.,7.,6.]),
                rna_half=np.array([110.,210.,325.,440.]),protein_half=np.array([180.,720.,1440.,2800.]),
                complex=np.array([True,False,True,False]),valid=np.array([True,True,True,False]))


def test_rest_and_capacity():
    z=np.zeros(4)
    for mode in MODES:
        f=simulate(small(),z,.2,96,mode,keep=True)
        assert f['boundary']<1.e-10 and f['balance']<1.e-10
        np.testing.assert_allclose(f['states'],1.,atol=1.e-11,rtol=0.)
        np.testing.assert_allclose(f['protein'],0.,atol=1.e-12)
        np.testing.assert_allclose(f['supply'],1.,atol=1.e-11)


def test_rest_is_dynamic_not_static_and_no_missing_predictions():
    c=small()
    m=np.array([1.,-.7,.45,0.])
    f=simulate(c,m,.5,96,'transit',keep=True)
    assert f['states'].shape==(6,4,10) and f['supply'].shape==(96,)
    assert f['balance']<1.e-12 and f['boundary']>1.e-6
    assert (f['states']>0).all() and (f['supply']>0).all()
    assert f['protein'][3]==0. and f['states'][-1,3,-1]!=1.
    assert f['states'][-1,1,-1]>f['states'][-1,1,-2]
    unscaled=simulate(c,m,.5,96,'unscaled')
    np.testing.assert_allclose(.75*unscaled['protein'],f['protein'],atol=1.e-12)
    fast=simulate(c,m,.5,96,'no_age')
    assert not np.allclose(f['protein'],fast['protein'])


def test_protein_with_equal_age_hazards_matches_scalar_decay():
    c=small()
    m=np.array([.81,-.55,.73,0.])
    steps=96
    f=simulate(c,m,.3,steps,'no_age',keep=True)
    # The young and mature mass sum has exactly the single-pool dynamics.
    # Last segment output still has a finite delay. Integrate with each held supply.
    i=2
    dt=1440./steps
    lam=8*300./c.length[i]
    k=np.log(2.)/c.protein_half[i]
    initial=np.ones(9)
    for j in range(steps):
        t=(j+.5)*dt
        drive=2.**(m[i]*(1.-2.**(-t/c.rna_half[i]))/(1.-2.**(-1440./c.rna_half[i])))
        cap=min(.8,10.*c.loading[i]/c.length[i])
        inlet=drive*f['supply'][j]/(1.-cap+cap*drive)
        def rhs(_,x):
            return np.r_[lam*(np.r_[inlet,x[:7]]-x[:8]),k*(x[7]-x[8])]
        sol=solve_ivp(rhs,[0.,dt],initial,method='DOP853',rtol=1.e-9,atol=1.e-11)
        assert sol.success
        initial=sol.y[:,-1]
    old=f['states'][-1,i]
    young=k/(np.log(2.)/120.+k)
    assert initial[-1]==pytest.approx(old[-2]*young+old[-1]*(1.-young),abs=1.e-9)


def test_continuous_ribosome_feedback_convergence():
    c=small()
    m=np.array([.81,-.55,.73,0.])
    r=np.log(2.)/c.protein_half
    b=np.log(2.)/120.
    speed=2400./c.length
    q=np.minimum(.8,10.*c.loading/c.length)
    def rhs(t,state):
        x=state.reshape(4,10)
        supply=4.-3.*np.average(x[:,:8].mean(1),weights=c.loading)
        amplitude=np.exp2(m*(1.-np.exp2(-t/c.rna_half))/(1.-np.exp2(-1440./c.rna_half)))
        z=amplitude*supply/(1.-q+q*amplitude)
        flow=speed[:,None]*(np.column_stack((z,x[:,:7]))-x[:,:8])
        return np.column_stack((flow,(b+r+b*c.complex)*(x[:,7]-x[:,8]),r*(x[:,8]-x[:,9]))).ravel()
    sol=solve_ivp(rhs,[0.,1440.],np.ones(40),method='Radau',rtol=1.e-9,atol=1.e-10)
    assert sol.success
    ref=sol.y[:,-1].reshape(4,10)
    coarse=simulate(c,m,.3,96,'transit',keep=True)
    fine=simulate(c,m,.3,384,'transit',keep=True)
    for idx in (8,9):
        err=lambda f: np.max(np.abs(ref[:,idx]-f['states'][-1,:,idx]))
        assert err(fine)<err(coarse)/2 and err(fine)<.001


def test_reject_undefined_or_unsupported_inputs():
    c=small()
    with pytest.raises(ValueError):
        simulate(c,np.ones(4),.25,96,'transit')
    with pytest.raises(ValueError):
        simulate(c,np.zeros(4),.25,71,'transit')
    with pytest.raises(ValueError):
        simulate(c,np.zeros(4),.25,96,'bad')
