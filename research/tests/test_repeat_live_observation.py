"""Small literal references before fitting a historical learner."""
import numpy as np
import pytest
import scripts.repeat_live_observation as study


def probe():
    rng=np.random.default_rng(16)
    f=np.tile([3,5,2],120)
    x=rng.random((len(f),30))
    x[:,0]=np.repeat([2,4,6],120)
    x[:,1]=rng.integers(2,8,len(f))
    x[:,2]=rng.integers(2,size=len(f))
    lag=rng.choice([-1,0,1,2],len(f))
    return f,x,lag


def test_visible_columns_ranks_ratios_and_no_later_rows():
    f,x,_=probe()
    z=study.features(x,f)
    assert z.shape==(len(f),52)
    np.testing.assert_array_equal(z[:,:29],x[:,1:])
    for i in [3,20,126,183,290]:
        chosen=x[(f==f[i])&(x[:,0]==x[i,0])]
        cols=[1,*range(11,30)]
        target=[np.mean((chosen[:,k]<x[i,k])+.5*(chosen[:,k]==x[i,k])) for k in cols]
        np.testing.assert_allclose(z[i,29:49],target)
        np.testing.assert_allclose(z[i,-3:],[
            x[i,11]/(.25+4*x[i,23]),x[i,12]/(.25+4*x[i,23]),x[i,23]/(.25+x[i,24])])
    x[120:,1:]*=2
    np.testing.assert_array_equal(study.features(x,f)[:120],z[:120])


def test_shuffle_preserves_every_image_and_split():
    f,x,lag=probe()
    new=study.shuffled(f,x[:,0],lag)
    np.testing.assert_array_equal(new[lag>0],lag[lag>0])
    assert np.any(lag!=new)
    for key in np.unique(f):
        for h in np.unique(x[:,0]):
            mask=(f==key)&(x[:,0]==h)
            np.testing.assert_array_equal(np.sort(new[mask]),np.sort(lag[mask]))
    np.testing.assert_array_equal(study.shuffled(f,x[:,0],lag),new)


def test_weights_rotation_and_boundaries():
    f=np.array([1,1,3,3,1,2,3,1])
    h=np.array([2,4,2,2,2,4,4,2])
    np.testing.assert_array_equal(study.rotate(np.arange(8),f,h),[7,1,3,2,0,5,6,4])
    weights=study.weights(f)
    np.testing.assert_allclose(np.bincount(f,weights=weights)[1:],len(f)/3.)
    z=np.tile(np.arange(52),(2,1))
    np.testing.assert_array_equal(study.boundary(z)[0],[10,11,22,23,24,27,49,50,51])


def test_probability_identity_and_no_future_query_inputs():
    f,x,lag=probe()
    z=study.features(x,f)
    query=z[:17].copy()
    query[:,4]=10.
    p,components,models=study.forecast(z,f,x[:,0],lag,query,f[:17],x[:17,0],rounds=3)
    assert p.shape==(17,11) and np.isfinite(p).all()
    g=components['interrupt']
    q=components['conditional']
    np.testing.assert_allclose(p[:,-1],(1.-g)*q)
    np.testing.assert_array_equal(p[:,2],q)
    np.testing.assert_allclose(p[:,3],q*(1.-np.mean(lag<0)))
    np.testing.assert_allclose(components['joint'].sum(1),1.)
    assert all(0.<=p.min()<=p.max()<=1. for p in (p,g,q))
    for key in ('conditional','interrupt','joint','direct','fake_interrupt','fake_conditional','boundary'):
        replay=study.from_nodes(models[key],study.boundary(query) if key=='boundary' else query)
        expected=components[key] if key=='joint' else components[key][:,None]
        np.testing.assert_allclose(replay,expected,rtol=0.,atol=2.e-12)


def test_constant_fit_and_traversal():
    rng=np.random.default_rng(3)
    x=rng.normal(size=(8,5))
    pred,model=study.learner(x,np.ones(8,int),np.arange(8),x,2)
    assert np.all(pred==1)
    np.testing.assert_allclose(study.from_nodes(model,x)[:,0],pred)


def test_resolved_excludes_all_interrupted(monkeypatch):
    f,x,lag=probe()
    z=study.features(x,f)
    calls=[]
    def mock_fit(values,target,group,query,rounds,*,joint=False):
        calls.append((values,target,group))
        raw=np.array([.25,.25,.5]) if joint else .25
        return np.tile(raw,(len(query),1)) if joint else np.full(len(query),raw),{}
    monkeypatch.setattr(study,'learner',mock_fit)
    study.forecast(z,f,x[:,0],lag,z[:2],f[:2],x[:2,0],rounds=1)
    assert len(calls)==7
    selected=[(a,b,c) for a,b,c in calls if np.array_equal(a,z[lag>=0])]
    assert len(selected)==1
    _,target,group=selected[0]
    np.testing.assert_array_equal(target,lag[lag>=0]>0)
    np.testing.assert_array_equal(group,f[lag>=0])
