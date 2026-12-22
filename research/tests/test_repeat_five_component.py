from itertools import product
import numpy as np
import pytest

from scripts.repeat_five_component import (METHODS, products, blocks, fit, project, issue, WIDTHS, GRID)


def test_separate_products_match_direct_participant_rows():
    rng=np.random.default_rng(42)
    f=rng.dirichlet(np.ones(65),size=(9,23)).cumsum(-1)[...,:-1]
    y=rng.integers(30,size=23)
    mean,centered=products(f,y)
    residual=f-(y[:,None]<=GRID[:-1])
    g=np.array([[np.average(a*b@WIDTHS) for a in residual] for b in residual])
    np.testing.assert_allclose(mean+centered,g,atol=1.e-12)
    m,d=blocks(g,f.mean(1),y)
    np.testing.assert_allclose(m,mean,atol=1.e-12)
    np.testing.assert_allclose(d,centered,atol=1.e-12)
    assert np.linalg.eigvalsh(d).min()>-1.e-12


def synthetic():
    rng=np.random.default_rng(14)
    mean=rng.normal(size=(4,6,6,5))
    cell=rng.normal(size=mean.shape)
    mean[:,:,:,1]*=.02
    cell[:,:,:,3]*=.02
    return np.stack([m.swapaxes(-1,-2)@m for m in (mean,cell)])


def test_held_site_cannot_enter_any_choice():
    grams=synthetic()
    original,info=fit(grams,2,first=3)
    grams[:,2]=np.nan
    altered,changed=fit(grams,2,first=3)
    np.testing.assert_array_equal(original,altered)
    assert info==changed
    assert original.shape==(8,2,6,5) and METHODS[-1]=='component_joint'
    np.testing.assert_allclose(original.sum(-1),1.,atol=1.e-12)
    assert original.min()>=0 and original[-1,0,:,1].mean()>.8 and original[-1,1,:,3].mean()>.8
    assert np.all(original[5,:,:,3:]==0.) and np.all(original[6,:,:,1:3]==0.)
    with pytest.raises(ValueError):
        fit(grams,None,first=3)


def test_weight_controls_and_tied_estimator():
    params,info=fit(synthetic(),None,first=3)
    np.testing.assert_array_equal(params[0,0],params[0,1])
    np.testing.assert_array_equal(params[1,0],params[0,0])
    np.testing.assert_array_equal(params[1,1],params[-1,1])
    np.testing.assert_array_equal(params[2,0],params[-1,0])
    np.testing.assert_array_equal(params[2,1],params[0,1])
    np.testing.assert_array_equal(params[3],.5*(params[0]+params[-1]))
    np.testing.assert_array_equal(params[4],np.repeat(params[4,:,:1],6,1))
    assert len(info)==9


def test_projection_has_minimum_loss_by_finite_enumeration():
    raw=np.array([[-1.,.6,.1,1.3],[1.2,.9,-.4,.4]])
    weights=np.array([2.,3.,1.,.5])
    corrected,gap=project(raw,weights)
    assert gap<1.e-10
    for v,chosen in zip(raw,corrected):
        error=lambda a: ((a-v)**2)@weights
        losses=[]
        for boundaries in product([0,1],repeat=3):
            segments=np.split(np.arange(4),np.flatnonzero(boundaries)+1)
            pred=np.empty(4)
            for s in segments:
                pred[s]=np.average(v[s],weights=weights[s]).clip(0,1)
            if np.diff(pred).min()>=0:losses.append(error(pred))
        assert error(chosen)==pytest.approx(min(losses))


def test_issue_preserves_tied_weights_and_is_permutation_invariant():
    rng=np.random.default_rng(42)
    forecasts=rng.dirichlet(np.ones(65),size=(5,17)).cumsum(-1)[...,:-1]
    weights,_=fit(synthetic(),1,first=3)
    p,gap=issue(forecasts,weights[:,:,1])
    assert gap<1.e-10 and p.min()>=0 and p.max()<=1. and np.diff(p,axis=-1).min()>=0
    np.testing.assert_allclose(p[0],np.einsum('i,ijk->jk',weights[0,0,1],forecasts),atol=1.e-12)
    q,_=issue(forecasts[:,::-1],weights[:,:,1])
    np.testing.assert_allclose(p,q[:,::-1],atol=1.e-12)


def test_reject_invalid_moments():
    with pytest.raises(ValueError):
        blocks(np.eye(3),np.ones((2,64)),np.arange(12))
    with pytest.raises(ValueError):
        project(np.ones((3,4)),np.zeros(4))
