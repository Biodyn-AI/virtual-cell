"""Small constructed area changes. Time is counted backwards from issue."""
import numpy as np
import pytest
from scripts.repeat_live_exchange import METHODS, paired, features, fit_all, coverage


def example():
    field=np.tile(np.repeat([0,1],4),12)
    ix=np.arange(len(field))
    x=np.zeros((len(ix),30))
    x[:,0]=np.repeat(np.arange(24,48,2),8)
    x[:,13]=np.log(np.tile([.5,1.5,1.,1.],24))
    x[:,15]=x[:,13]+2*np.log(3.)
    x[:,17]=np.tile([-.4,.3,-.25,.25],24)
    x[:,19]=np.tile([-.2,.4,.1,-.25],24)
    rng=np.random.default_rng(575)
    xy=rng.normal(size=(len(ix),2))*3.
    disp=rng.normal(size=(len(ix),5,2))*.2
    disp[:,0]=0.
    x[:,25]=np.linalg.norm(disp[:,4],axis=1)
    scale=np.full(len(ix),3.)
    return x,field,ix,xy,disp,scale


def test_one_pair_boundary_and_weight():
    p=np.zeros((2,5,2))
    p[1,:,0]=[1.5,2.5,2.5,2.5,1.]
    a=np.array([[1.,2.,1.5],[1.,.25,.2]])
    f=paired(p,a)
    np.testing.assert_allclose(f['joint'][0],[.75,.25,.25*np.tanh(1.),1/3,1/6,-np.tanh(.5)/6])
    assert not f['joint'][1].any()
    np.testing.assert_array_equal(f['joint'],f['rotated'])
    np.testing.assert_allclose(f['image'][0],[.625,.375,0.,.25,.25,0.])
    np.testing.assert_allclose(f['geometry'][0,[1,4]],[1/3,1/6])


def test_growth_shuffled_among_peers_only():
    p=np.zeros((3,5,2))
    p[:,0,0]=[0.,1.5,3.]
    a=np.array([[1.,2.,2.],[1.,.5,.75],[1.,1.,1.]])
    f=paired(p,a)
    w=.5+1/17
    np.testing.assert_allclose(f['joint'][0,[1,4]],[.25/(1+w),.125/(1+w)])
    np.testing.assert_allclose(f['rotated'][0,[1,4]],[.5/(17*(1+w)),.25/(17*(1+w))])
    np.testing.assert_array_equal(f['focal'][0],[1.,1.])
    with pytest.raises(ValueError):paired(p,a*0.)


def test_singleton_and_no_compensation():
    p=np.zeros((1,5,2))
    for matrix in paired(p,np.array([[1.,2.,3.]])).values():assert not matrix.any()
    a=np.array([[1.,2.,2.],[1.,2.,1.]])
    f=paired(np.zeros((2,5,2)),a)
    np.testing.assert_allclose(f['joint'][:,[0,3]],f['focal'])
    assert not f['joint'][:,[1,2,4,5]].any()


def test_shape_units_reflection_translation_and_order():
    x,f,ix,xy,d,s=example()
    valid,base=features(x,f,ix,xy,d,s)
    assert valid.all()
    rotate=np.array([[0.,-1.],[-1.,0.]])
    x[:,15]+=2*np.log(7.)
    shuffled=np.random.default_rng(99).permutation(len(ix))
    _,changed=features(*(a[shuffled] for a in [x,f,ix,7*xy@rotate+5.,d@rotate,s*7]))
    for k in base:
        np.testing.assert_allclose(base[k][shuffled],changed[k],atol=2.e-14,rtol=0.)


def test_clock_isolation_and_blocked_later_clock():
    x,f,ix,xy,d,s=example()
    _,base=features(x,f,ix,xy,d,s)
    cut=(f==1)&(x[:,0]==36.)
    _,single=features(*(a[cut] for a in [x,f,ix,xy,d,s]))
    for k in base:np.testing.assert_array_equal(base[k][cut],single[k])
    for column in (0,15,25):
        bad=x.copy()
        bad[-1,column]+=2
        with pytest.raises(ValueError):features(bad,f,ix,xy,d,s)
    with pytest.raises(ValueError):features(x,f,ix*0,xy,d,s)


def test_gate_rejects_missing_early_split_overlap():
    y=np.array([1,0,1,0])
    joint=np.ones((5,6))
    use=np.ones(5,bool)
    report=coverage(joint,use,y,2)
    assert report['early_overlap_splits']==2
    for expected in [0,3]:
        with pytest.raises(ValueError):coverage(joint,use,y,expected)
    with pytest.raises(ValueError):coverage(joint,use*False,y,2)
    joint[:4]=0.
    with pytest.raises(ValueError):coverage(joint,use,y,2)


def test_masks_and_ridge_clip():
    x,f,ix,xy,d,s=example()
    supported,design=features(x,f,ix,xy,d,s)
    z=np.full((len(ix),10),.1)
    supported[-1]=False
    n=len(ix)//2
    y=(np.arange(n)%4==0)
    pred,info=fit_all(x,z,f,y,supported,design)
    assert pred.shape==(n,15) and len(METHODS)==15 and METHODS[-1]=='exchange_joint'
    np.testing.assert_allclose(pred[:,0],.1)
    assert pred[-1,-1]==pred[-1,0] and pred[:,1:-3].min()>0.
    assert max(a['gradient'] for a in info.values())<1.e-6
    with pytest.raises(ValueError):fit_all(x,z,f,np.r_[y,True],supported,design)
