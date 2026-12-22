"""Numerical and split checks with synthetic data only."""
import numpy as np
import pytest
from scripts import repeat_percentile_shrink_fit as s


def grams(seed=214):
    rng=np.random.default_rng(seed)
    matrices={}
    for site in 'ABCDEF':
        design=rng.normal(size=(248,193))*.004
        design[:,:71]+=rng.normal(size=(248,1))*.23
        matrices[site]=design.T@design/len(design)
    return matrices


def test_penalty_layout_and_kkt():
    gram=grams()['A']
    assert s.GRID.shape==(432,5) and s.SMALL.shape==(27,3)
    params=np.array([[.25,4,256,1,4],[1,1,1,1,1]])
    penalties=s.penalties(params)
    expected=np.r_[np.full(71,.25e-6),np.full(44,4e-4),np.full(66,256e-4),np.tile([1e-4,4e-4],6)]
    np.testing.assert_array_equal(penalties[0],expected)
    for coeff,p in zip(s.ridges(gram,params),penalties,strict=True):
        a=np.r_[np.ones(71),np.zeros(122)]
        system=np.block([[gram+np.diag(p),a[:,None]],[a[None,:],np.zeros((1,1))]])
        solution=np.linalg.solve(system,np.r_[np.zeros(193),1.])
        np.testing.assert_allclose(solution[:-1],coeff,atol=2e-10,rtol=0.)
    with pytest.raises(ValueError):
        s.ridges(gram*np.nan,params)
    with pytest.raises(ValueError):
        s.ridges(gram,np.zeros_like(params))


def test_mixing_exact_two_options():
    # Held residuals with optimum at [.8,.2]. The original prior is option 1.
    gram=np.diag([1.,4.])
    weights,gap,updates=s.mix(gram,1)
    np.testing.assert_allclose(weights,[.8,.2],atol=1.e-12)
    assert gap<1.e-12 and updates==1
    reg=s.penalized(gram,1)
    x=np.array([.54,.46])
    d=x-np.array([0.,1.])
    np.testing.assert_allclose(x@reg@x,x@gram@x+.25*(d@gram@d),atol=1.e-13)
    fixed,_,_=s.mix(np.full((4,4),.23),2)
    np.testing.assert_array_equal(fixed,[0.,0.,1.,0.])


def test_nested_uses_unseen_sites_only():
    hist=grams()
    grid=np.array([[1.,1.,1.,1.,1.],[1,4,4,4,4],[1,256,256,256,256],[.25,1,4,1,4]])
    small=np.unique(grid[:,:3],axis=0)
    out=s.nested(hist,'A',grid=grid,small=small)
    changed={**hist,'A':np.full((193,193),np.nan)}
    masked=s.nested(changed,'A',grid=grid,small=small)
    for k in out:
        np.testing.assert_array_equal(masked[k],out[k])
    assert out['training']==list('BCDEF')
    for hold,training in zip(out['training'],out['inner_sources'],strict=True):
        assert set(training)==set('BCDEF')-{hold}
    w=out['weights']
    np.testing.assert_allclose(w[:,:71].sum(1),1.,atol=1.e-12)
    np.testing.assert_array_equal(w[3,181:],np.zeros(12))
    assert np.all(out['mixtures']>=0.)
    np.testing.assert_allclose(out['mixtures'].sum(1),1.)
    # A direct re-fit on CDEF recovers inner B risks with all mixtures frozen.
    train=np.mean([hist[k] for k in 'CDEF'],axis=0)
    fits=np.vstack((s.ridges(train,grid),s.ridges(train,small)))
    coefficients=out['mixtures']@fits
    direct=np.array([coef@hist['B']@coef for coef in coefficients])
    np.testing.assert_allclose(direct,out['cv_losses'][0],atol=1.e-13)
    assert out['cv_losses'].shape==(5,6)
    assert len(s.nested(hist,None,grid=grid,small=small)['training'])==6


def test_no_feedback_excludes_last_twelve():
    train=grams()['D']
    altered=train.copy()
    altered[181:,:]+=3.
    altered[:,181:]+=3.
    np.testing.assert_array_equal(s.ridges(train,s.SMALL),s.ridges(altered,s.SMALL))
