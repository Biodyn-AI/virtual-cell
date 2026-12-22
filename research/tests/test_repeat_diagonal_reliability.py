import numpy as np
import pytest
from scipy.optimize import minimize
from scripts import repeat_diagonal_reliability as r


def test_visible_weighted_quantile_vs_naive():
    rng=np.random.default_rng(42)
    x=rng.random((18,4))*100
    x[0,0]=100.
    x[3,3]=0.
    q=r.context(x)
    for i in range(len(x)):
        for j in range(4):
            observed=np.arange(4)!=j
            neighbors=[]
            for k in range(len(x)):
                if k==i:
                    continue
                delta=x[i,observed]-x[k,observed]
                distance=np.sqrt(np.mean(delta**2))
                value=np.clip(x[k,j]+np.clip(np.median(delta),-10,10),0,100)
                neighbors.append((value,distance))
            width=max(5.,sorted(d for v,d in neighbors)[11])
            score=sorted((v,np.exp(-.5*d*d/(width*width))) for v,d in neighbors)
            for l,target in enumerate((.2,.5,.8)):
                total=sum(w for v,w in score)
                m=0.
                for v,w in score:
                    m+=w
                    if m>=target*total:
                        assert v==pytest.approx(q[i,j,l])
                        break
    np.testing.assert_allclose(r.context(x[::-1])[::-1],q)
    modified=x.copy(); modified[5,2]+=1.
    np.testing.assert_allclose(r.context(modified)[5,2],q[5,2])
    with pytest.raises(ValueError):
        r.context(x[:1])


def test_synthetic_shifts_project_limits_and_ignore_zero_changes():
    x=np.array([[100,96,55,0],[100,88,67,0],[100,77,20,0]],float)
    q=r.context(x)
    curves=r.features(x,q,20.,True)
    assert np.all(curves[0][:,1]<=100.)
    assert np.sum(curves[1])==9
    changed=r.features(x,q,20.,False)
    assert np.sum(changed[1])==12 and changed[0][:,1].max()==120
    assert np.array_equal(r.features(x,q,0.,True)[1],np.ones(12,bool))


def test_ridge_optimum():
    rng=np.random.default_rng(45)
    f=rng.normal(size=(75,10))*3
    x=rng.normal(size=75)
    weights=np.ones(len(x))/len(x)
    w,err=r.learn(f,x,weights,.25)
    center=np.r_[np.zeros(6),np.full(4,.25)]
    def value(beta):
        return weights@np.sqrt(1+(f@beta-x)**2)+.125*np.sum((beta-center)**2)
    ref=minimize(value,center,method='BFGS',tol=1.e-10)
    assert value(w)==pytest.approx(ref.fun,abs=1.e-10)
    assert err<1.e-8


def test_head_controls_and_ties():
    x=np.array([[100,90,25,0],[100,90,35,5],[100,90,35,5]],float)
    p=np.repeat(np.array([[.2,.4,.6,.8]]),3,axis=0)
    d=np.repeat(np.array([[10.,-50.,2.,-3.]]),3,axis=0)
    b=r.design('flank_reliability',x,p,d,np.ones(3)*10.)
    assert b.shape==(3,10)
    np.testing.assert_allclose(b[0],[4.,2.,2.,0.,10.,8.,.6,-4.,1.,-1.2])
    np.testing.assert_allclose(r.design('rotated',x,p,d,np.ones(3)*10.),
        r.design('flank_reliability',x,np.roll(p,1,axis=1),d,np.ones(3)*10.))
    merged=r.design('symmetric',x,p,d,np.ones(3)*10.)
    assert merged.shape==(3,8)
    np.testing.assert_allclose(merged[:,6],b[:,6]+b[:,7])
    assert not r.design('without_detector',x,p,d,np.ones(3))[:,5:].any()
    assert not r.design('without_repair',x,p,d,np.ones(3))[:,6:].any()


def test_detector_training_and_measurement_bounds():
    rng=np.random.default_rng(45)
    x=rng.uniform(0.,100.,size=(36,4))
    x[:,0]=100.
    x[:8,3]=0.
    z=[x,x[4:]+1.]
    model=r.detector(z,True)
    assert len(model.estimators_)==128 and model.n_jobs==1
    p,d=r.evaluate(model,x)
    assert p.shape==x.shape and np.all((0<=p)&(p<=1))
    assert d.shape==p.shape
    stats=r.challenge(model,x)
    assert len(stats)==3 and min(v['auc'] for v in stats)>=0.
