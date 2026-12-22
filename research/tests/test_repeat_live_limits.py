import itertools
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scripts import repeat_live_limits as b


def test_order_against_all_permutations_and_shift_limits():
    rng=np.random.default_rng(42)
    for n in range(1,7):
        for i in range(5):
            p=rng.random(n) if i else np.ones(n)*.3
            y=rng.integers(0,2,n)
            x=np.zeros((n,6))
            values=b.image(p,y,x)
            def loss(v):
                return np.sum((np.asarray(v)-y)**2)
            permutation=min(loss(v) for v in itertools.permutations(p))
            shift=minimize_scalar(lambda t:loss(p+t),method='bounded',bounds=(-p.min(),1.-p.max()),
                                  options={'xatol':1.e-13})
            assert values['perfect_order']==pytest.approx(loss(p)-permutation,abs=1.e-10)
            assert values['image_shift']==pytest.approx(loss(p)-shift.fun,abs=1.e-6)
            if np.ptp(p)>0:
                z=p-p.mean()
                cap=min(p.mean()/(-z.min()),(1-p.mean())/z.max())
                best=minimize_scalar(lambda t:loss(p.mean()+z*t),bounds=(0.,cap),method='bounded',
                                     options={'xatol':1.e-12})
                assert values['image_spread']==pytest.approx(loss(p)-best.fun,abs=1.e-6)
            else:
                assert values['image_spread']==pytest.approx(0.)
            assert values['shift_relaxed']>=values['image_shift']-1.e-10


def test_fractional_top_and_interruptions():
    p=np.array([.15,.8,.8,.1,.02])
    lag=np.array([-1,1,0,1,-1])
    v=b.image(p,lag,np.zeros((5,6)))
    assert v['interrupted']==pytest.approx(.15**2+.02**2)
    assert v['top_tenth']==pytest.approx(.25*(.2**2+.8**2))
    assert v['top_split']==pytest.approx(.25*.2**2)
    assert v['missed_split']==pytest.approx(.75*.2**2+.9**2)
    assert v['top_false']==pytest.approx(.25*.8**2)
    assert v['split']+v['nonsplit']==pytest.approx(np.sum((p-(lag>0))**2))
    with pytest.raises(ValueError):
        b.image(np.array([1.2]),np.array([1]),np.zeros((1,6)))


def test_required_bounds():
    gap=np.array([-.4,-.2,0.])
    assert b.required(gap,np.ones(3),.25)==pytest.approx(.3)
    assert b.required(gap,np.ones(3),None)==pytest.approx(.4)
    assert b.required(gap,np.zeros(3),.25) is None
    assert b.required(np.array([0.]),np.zeros(1),None) is None
    assert b.required(np.array([1.]),np.zeros(1),None)==0.


def test_resample_and_exact():
    m=np.array([[.12,.1,.14],[.04,.5,.5],[.35,.01,.3]])
    d=np.random.default_rng(367).multinomial(3,[1/3]*3,100)
    ans=b.minima(d,m)
    expected=np.array([min(row@m/3) for row in d])
    np.testing.assert_allclose(ans,expected)
    k,w=b.exact(3)
    brute=np.array([min(m[list(combo)].mean(0)) for combo in itertools.product(range(3),repeat=3)])
    assert np.dot(w,b.minima(k,m))==pytest.approx(brute.mean())
    assert len(k)==10 and w.sum()==pytest.approx(1.)


def test_pairs_and_blocks():
    x=np.array([[.2,.3,.5],[.3,.1,.5],[.8,.7,.4],[.4,.4,.4]])
    y=np.array([0.,0.,1.,0.])
    field=np.array([0,2,0,2])
    expected=[]
    for unit in (0,2):
        take=field==unit
        estimates=[((x[:,i]+x[:,j])*.5-y)**2 for i,j in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]]
        expected.append([z[take].mean() for z in estimates])
    labels,z=b.errors(field,x,y,['a','b','c'])
    assert labels==['a','b','c','a+b','a+c','b+c']
    np.testing.assert_allclose(z,expected)
