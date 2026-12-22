import numpy as np
import pytest
from scripts.repeat_five_control import coefficients, predict, decision, METHODS, GRID


def inputs():
    rng=np.random.default_rng(535)
    x=rng.normal(size=(4,128,20))
    y=rng.integers(30,size=(4,128,6))
    idx=np.stack([rng.permutation(128)[:32] for _ in range(4)])
    w=rng.uniform(size=(4,128))
    old=rng.random((4,11,6,64))
    old.sort(axis=-1)
    return x,y,w,idx,old


def test_solvers_match_explicit_augmented_fits_and_exclude_person():
    x,y,*_=inputs()
    peer,own,full,gap=coefficients(x[:,:96],y[:,:96],verify=True)
    assert gap<1.e-10
    y[0]=0
    another,_,second,_=coefficients(x[:,:96],y[:,:96])
    np.testing.assert_allclose(another[0],peer[0],atol=1.e-12)
    assert not np.allclose(second[0],full[0])
    z=x[0,:96]-x[0,:96].mean(0)
    b=(y[0,:96,:,None]<=GRID[:-1]).reshape(96,-1)
    direct=np.linalg.lstsq(np.vstack([z,np.sqrt(192)*np.eye(20)]),
                           np.vstack([b-b.mean(0),np.sqrt(192)*peer[0]]),rcond=None)[0]
    np.testing.assert_allclose(direct,second[0],atol=1.e-12)
    assert own.shape==full.shape==(4,20,384)


def test_all_held_outcomes_are_excluded():
    x,y,w,idx,old=inputs()
    first,_=predict(x,y,w,idx,old)
    assert first.shape==(4,8,6,64) and METHODS[-1]=='control_joint'
    y[np.arange(4)[:,None],idx]=5000
    second,_=predict(x,y,w,idx,old)
    np.testing.assert_array_equal(first,second)
    assert first.min()>=0 and first.max()<=1 and np.diff(first,axis=-1).min()>=0


def test_zero_feature_difference_leaves_all_anchors_intact():
    x,y,w,idx,old=inputs()
    p,_=predict(np.zeros_like(x),y,w,idx,old)
    for i,k in enumerate(METHODS):
        anchor={'control_pool':2,'control_personal':0}.get(k,-1)
        np.testing.assert_allclose(p[:,i],old[:,anchor],atol=1.e-12)


def test_permutation_and_rotation_control():
    x,y,w,idx,old=inputs()
    direct,_=predict(x,y,w,idx,old)
    order=[3,0,2,1]
    varied,_=predict(x[order],y[order],w[order],idx[order],old[order])
    for i,k in enumerate(METHODS):
        if k=='control_rotated':
            assert not np.allclose(varied[:,i],direct[order,i])
        else:
            np.testing.assert_allclose(varied[:,i],direct[order,i],atol=1.e-11,rtol=0.)


def test_invalid_blocks():
    x,y,w,idx,old=inputs()
    idx[:,0]=idx[:,1]
    with pytest.raises(ValueError):
        predict(x,y,w,idx,old)


def test_decision_requires_same_sites_and_vetoes_harm():
    def row(lo=1.,hi=2.,omit=.2):
        return dict(interval97_5=[lo,hi],leave_one_gain=[omit])
    d={k:{v:row() for v in ('full','full_65536','control_peer','control_rotated','smooth_joint')}
       for k in ('A','B','C')}
    d['C']['full']=row(-1.)
    assert decision(d)['advance'] and decision(d)['attributed']
    d['A']['full_65536']=row(-1.)
    assert not decision(d)['advance']
    d['A']['full_65536']=row()
    d['A']['control_peer']=row(omit=-.01)
    d['B']['control_rotated']=row(-1.)
    assert decision(d)['advance'] and not decision(d)['attributed']
    d['C']['full']=row(-1.,-.01)
    assert not decision(d)['advance']
