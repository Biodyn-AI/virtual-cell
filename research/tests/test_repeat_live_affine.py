"""Synthetic tests for the issue-time relative motion and the fixed correction."""
import numpy as np
import pytest
from scipy.special import expit,logit
from scripts import repeat_live_affine as model


def test_local_fit_matches_augmented_regression():
    rng=np.random.default_rng(42)
    # Nearly planar and exactly collinear peer clouds must not create extreme slopes.
    x=rng.normal(size=(6,5,5,2))
    x[0,:,:,-1]=0.
    x[1,:,:,-1]*=1.e-10
    residual=model.local(x[:,0],x[:,1:])
    for i,group in enumerate(x):
        for j in range(4):
            center=group[1:,j+1].mean(0)
            change=group[1:,j]-group[1:,j+1]
            basis=group[1:,j+1]-center
            penalty=.25*(1+np.sum(basis**2))
            design=np.vstack([basis,np.sqrt(penalty)*np.eye(2)])
            label=np.vstack([change-change.mean(0),np.zeros((2,2))])
            coef=np.linalg.lstsq(design,label,rcond=None)[0]
            prediction=change.mean(0)+(group[0,j+1]-center)@coef
            np.testing.assert_allclose(residual[i,j],group[0,j]-group[0,j+1]-prediction,atol=2.e-13)


def test_summary_and_stationary_frame():
    v=np.zeros((2,4,2))
    v[0,0]=[1,0]
    v[0,1]=[-1,0]
    np.testing.assert_allclose(model.summaries(v),[[np.log(5),np.log(1+4/3),0,-1/1.0025,0],[0]*5])
    x=np.arange(12.).reshape(6,1,2)+np.arange(5.)[None,:,None]
    support,terms=model.frame(x)
    assert support.any()
    np.testing.assert_allclose(terms['joint'],0,atol=1.e-12)
    np.testing.assert_allclose(terms['translation'],0,atol=1.e-12)


def test_fourth_neighbor_ties_and_too_few_peers():
    positions=np.array([[0,0],[1,0],[2,0],[3,0],[4,0],[0,4.]])
    positions=np.repeat(positions[:,None],5,axis=1)
    assert not model.frame(positions[:4])[0].any()
    assert model.frame(positions[:5])[0].all()
    support,terms=model.frame(positions)
    assert not support[0]
    assert all(not v[0].any() for v in terms.values())
    positions[5,:,1]+=2.e-6
    assert model.frame(positions)[0][0]


def test_focal_motion_and_common_camera_translation():
    rng=np.random.default_rng(4)
    x=rng.normal(size=(9,5,2))
    _,values=model.frame(x)
    _,new=model.frame(x+np.arange(10).reshape(1,5,2))
    for k in ('joint','translation','image','deformation'):
        np.testing.assert_allclose(new[k],values[k],atol=1.e-12)
    assert np.max(abs(values['raw']-new['raw']))>.1
    x[0,0]+=1.5
    _,edited=model.frame(x)
    assert not np.allclose(values['joint'][0],edited['joint'][0])
    np.testing.assert_array_equal(values['deformation'][0],edited['deformation'][0])


def test_rigid_transform_and_row_order():
    rng=np.random.default_rng(44)
    x=rng.normal(size=(13,5,2))
    order=rng.permutation(len(x))
    orthogonal=np.array([[.6,.8],[.8,-.6]])
    _,orig=model.frame(x)
    _,other=model.frame((x@orthogonal+3.)[order])
    for key in orig:
        np.testing.assert_allclose(other[key],orig[key][order],atol=1.e-12)


def test_image_isolation_and_rotation():
    rng=np.random.default_rng(7)
    keys=rng.permutation(16)
    field=np.zeros(16)
    hours=np.repeat([24,26],8)
    x=rng.normal(size=(16,5,2))
    support,values=model.spatial(x,field,hours,keys)
    assert support.all()
    first=keys[:8].argsort()
    np.testing.assert_array_equal(values['rotated'][first],values['joint'][np.roll(first,1)])
    x[8:]=0
    a,b=model.spatial(x,field,hours,keys)
    assert not a[8:].any()
    for k in values:np.testing.assert_array_equal(b[k][:8],values[k][:8])


def test_anchor_and_unsupported_rows():
    z=np.tile([.1,.2,.3,.4],(32,1))
    half=expit(logit(.35)+(logit(.2)-logit(.1))*.5)
    np.testing.assert_allclose(model.anchor(z,32),(.3+half)*.5)
    np.testing.assert_allclose(model.anchor(z,0),.3)
    rng=np.random.default_rng(9)
    x=rng.normal(size=(32,5))
    p=np.linspace(.05,.4,32)
    y=rng.integers(2,size=20)
    weights=np.arange(20)%4
    unsupported=np.zeros(len(x),bool)
    actual,info=model.fit(x,p,y,weights,unsupported)
    np.testing.assert_array_equal(actual,p[20:])
    assert info['gradient']==0
    unsupported[1::2]=True
    actual,info=model.fit(x,p,y,weights,unsupported)
    np.testing.assert_array_equal(actual[::2],p[20::2])
    assert np.max(np.abs(logit(actual)-logit(p[20:])))<=np.log(4)+1.e-12
    assert info['gradient']<1.e-6 and info['discrepancy']<1.e-7


def test_model_forecasts_unchanged_when_later_inputs_change():
    rng=np.random.default_rng(791)
    hours=np.repeat(np.arange(24,48,2),9)
    n=len(hours)
    x=rng.normal(size=(n,30))
    x[:,0]=hours
    ix=np.arange(n)
    z=rng.uniform(.01,.5,size=(n,10))
    field=np.zeros(n)
    pos=rng.normal(size=(n,5,2))
    y=rng.integers(2,size=n//2)
    a,info=model.forecasts(x,pos,z,field,ix,y)
    assert a.shape==(54,11) and len(model.METHODS)==11
    assert model.METHODS[-1]=='affine_joint'
    pos[-9:]*=-.5
    z[-9:]=.02
    x[-9:,1:]*=2
    b,_=model.forecasts(x,pos,z,field,ix,y)
    np.testing.assert_allclose(a[:-9],b[:-9],rtol=0.,atol=1.e-14)
    with pytest.raises(ValueError):model.forecasts(x,pos,z,field,ix,y[:-1])
    x[-1,0]=48
    with pytest.raises(ValueError):model.forecasts(x,pos,z,field,ix,y)
