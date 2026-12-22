"""Small direct fits independent of the two-coefficient fast path."""
import numpy as np
import pytest
from scipy.optimize import lsq_linear
from scripts.repeat_live_dispersion import NAMES,anchor,fit,transform,assert_order


def literal(p,y,f,h,name):
    keep=h>=h.max()-10 if name=='disp_newest' else np.ones(len(h),bool)
    weights=[]
    rows=[]
    for i in np.flatnonzero(keep):
        local=np.flatnonzero(keep&(f==f[i]))
        t=np.ones(len(h)) if name=='disp_equal' else 2.**(h/12)
        weights.append(t[i]/t[local].sum())
        def entry(j):
            q=p[j]
            return np.array([q*(1-q)**2,q*q*(1-q),y[j]-q])
        mean=np.mean([entry(j) for j in local if h[j]==h[i]],axis=0)
        rows.append(mean if name=='disp_mean' else entry(i) if name=='disp_total' else entry(i)-mean)
    penalty={'disp_light':.1,'disp_strong':10}.get(name,1.)
    a=np.asarray(rows)*np.sqrt(np.array(weights)*len(rows)/sum(weights))[:,None]
    design=np.vstack([a[:,:2],np.eye(2)*np.sqrt(penalty)])
    response=np.r_[a[:,2],0.,0.]
    if name=='disp_shift':
        design=design.sum(1,keepdims=True)
    opt=lsq_linear(design,response,bounds=(-.95,.95),method='bvls',tol=1.e-13)
    assert opt.success
    return np.broadcast_to(opt.x,(2,))


def test_small_fits():
    rng=np.random.default_rng(346)
    f=np.array([1]*24+[7]*12+[8]*5)
    h=np.tile([24.,26.,36.,38.],11)[:len(f)]
    p=rng.random(len(h))
    y=np.array(p<.4,dtype=int)
    for k in NAMES:
        np.testing.assert_allclose(fit(p,y,f,h,k),literal(p,y,f,h,k),atol=2.e-12,rtol=0.)
    assert np.abs(fit(p,y,f,h,'disp_light')).max()==.95


def test_center_removes_constant_errors():
    p=np.repeat([.05,.2,.9],4)
    h=np.repeat([24.,26.,40.],4)
    y=np.tile([0.,1.,1.,1.],3)
    f=np.zeros(len(h),int)
    np.testing.assert_array_equal(fit(p,y,f,h,'dispersion'),[0.,0.])
    assert np.linalg.norm(fit(p,y,f,h,'disp_total'))>.01


def test_ranking_and_ties():
    p=np.r_[np.linspace(0,1,1001),.01,.01]
    for a in [-.95,.95]:
        for b in [-.95,.95]:
            q=transform(p,[a,b])
            assert_order(p,q)
            assert q[0]==0. and q[1000]==1.
            assert np.diff(q[:1001]).min()>.05/1000.-1.e-14
    with pytest.raises(ValueError):
        assert_order(p,-p)
    with pytest.raises(ValueError):
        assert_order(np.array([1.,1.]),np.array([.9,1.]))
    with pytest.raises(ValueError):
        transform(p,[1.,0.])


def test_anchor_columns():
    z=np.arange(20).reshape(2,10)/20.
    p=(z[:,3]+z[:,7])/2
    np.testing.assert_allclose(anchor(z,16,.25,'dispersion'),(p+.25)/2.)
    np.testing.assert_allclose(anchor(z,0,0.,'disp_timing'),0.)
    np.testing.assert_allclose(anchor(z,32,.1,'disp_timing'),(2*z[:,7]+.1)/3.)
    np.testing.assert_allclose(anchor(z,2,.25,'disp_raw'),p)
    np.testing.assert_allclose(anchor(z,2,.25,'disp_other'),(z[:,6]+z[:,8])/2.)
    with pytest.raises(ValueError):
        anchor(z,3,.1,'alternative')


def test_response_invariant_for_new_queries():
    p=np.array([.22,.16,.7,.12,.19,.3])
    f=np.repeat([3,5],3)
    coef=fit(p,np.array([1,0,1,0,1,0]),f,np.ones(len(p))*24,'dispersion')
    np.testing.assert_allclose(transform(p,coef),transform(np.r_[.4,p,.9],coef)[1:-1],atol=0.,rtol=0.)


def test_stable_lower_tail():
    # The unexpanded sum lost two adjacent bits through cancellation.
    p=np.array([float.fromhex('0x1.9646e3d08ede9p-8'),float.fromhex('0x1.9646e3d08edebp-8')])
    coef=[-.7623342812471023,.95]
    assert_order(p,transform(p,coef))


def test_binary64_collision_keeps_earlier_value():
    from scripts.repeat_live_dispersion import chronological
    q=float.fromhex('0x1.c17946a282606p-9')
    a=np.nextafter(q,1.)
    z=np.array([q,a,a,q,q])
    t=np.array([90.,78.,90.,90.,90.])
    coef=[-.33901915342596267,.18898704921761691]
    raw=transform(z,coef)
    assert raw[0]==raw[1]
    fixed,count=chronological(z,t,coef)
    assert_order(z,fixed)
    assert count==3
    assert fixed[0]==np.nextafter(raw[1],0.)
    assert fixed[1]==raw[1]==chronological(z[1:2],t[1:2],coef)[0][0]
