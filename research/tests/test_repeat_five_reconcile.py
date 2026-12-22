import numpy as np
import pytest
from scipy.optimize import brentq

from scripts.repeat_five_reconcile import allocate, reconcile


def test_uniform_yields_closed_form_including_empty_sides():
    rng=np.random.default_rng(349)
    q=rng.random((79,6))
    q[:,0]=0
    q[:,1]=1
    q[0,2:]=1
    q[2,2:]=0
    density=np.ones((79,6,16))/16.
    pred,info=reconcile(density,q)
    np.testing.assert_allclose(pred,(1.-q.mean(0)+q)/2,rtol=0.,atol=2.e-11)
    assert info['mass']<1.e-11


def test_recover_exact_bin_mean_from_its_own_crossing_probability():
    rng=np.random.default_rng(7)
    p=rng.dirichlet(np.ones(16),size=(49,6))
    for _ in range(60):
        p/=p.sum(0)
        p/=p.sum(-1,keepdims=True)
    f=np.array([.01,.5,.317,.4375,.96,.29])
    q=(p*np.clip(np.arange(1,17)-16*f[:,None],0.,1.)).sum(-1)
    pred,info=reconcile(p,q)
    np.testing.assert_allclose(pred,p@((np.arange(16)+.5)/16),rtol=0.,atol=2.e-11)
    assert info['log_contrast']<1.e-11


def test_two_by_two_solution_matches_independent_quadratic():
    p=np.array([[.15,.66],[.21,.04]])
    mass=np.array([.3,.7])
    fractions=np.array([.25,.25])
    q,info=allocate(p,mass,fractions)
    ratio=.15*.04/(.66*.21)
    a=brentq(lambda x:x*(.2+x)-ratio*(.3-x)*(.5-x),0.,.3)
    np.testing.assert_allclose(q,[[a,.3-a],[.5-a,.2+a]],atol=3.e-11,rtol=0.)
    assert info['mass']<1.e-11


def test_balancing_skips_empty_pieces_and_zero_mass_rows():
    p=np.ones((4,3))
    q,_=allocate(p,np.array([0.,.25,.75,0.]),np.array([.2,.05,0.]))
    np.testing.assert_allclose(q,[[0.,0.,0.],[.2,.05,0.],[.6,.15,0.],[0.,0.,0.]])


def test_symmetry_over_people_rows_and_markers():
    rng=np.random.default_rng(400)
    q=rng.random((39,6))
    p=rng.dirichlet(np.ones(16),size=(39,6))
    score,_=reconcile(p,q)
    other,_=reconcile(p[::-1,::-1],q[::-1,::-1])
    np.testing.assert_allclose(other,score[::-1,::-1],atol=2.e-13,rtol=0.)
    np.testing.assert_allclose(score.mean(0),.5,atol=1.e-10,rtol=0.)


def test_incompatible_inputs_rejected():
    with pytest.raises(ValueError):
        allocate(np.ones((4,2)),np.ones(4),np.array([.25,.25]))
    with pytest.raises(ValueError):
        reconcile(np.ones((3,6,16))/16,np.full((3,6),1.01))
    with pytest.raises(ValueError):
        reconcile(np.zeros((3,6,16)),np.full((3,6),.2))
