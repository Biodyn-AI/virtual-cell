"""Shared-weight rank expectations checked by literal enumeration of ordered pairs."""
import numpy as np
from scripts import systems_protein_shared_rank as r


def literal(w,y):
    # All queries, including the self-comparison, receive equal mass.
    out = np.zeros((len(w),y.shape[1]))
    for i,wi in enumerate(w):
        for wj in w:
            for a,x in enumerate(wi):
                for b,z in enumerate(wj):
                    out[i] += x*z*((y[a]>y[b])+.5*(y[a]==y[b]))/len(w)
    return out


def test_common_draws_not_averaged_before_comparing():
    y = np.array([[1,1],[1,1],[4,2],[8,1]])
    w = np.array([[.4,.2,.3,.1],[.5,.1,.1,.3],[.2,.3,.2,.3]])
    draws = np.array([[1.,2.,3.,1.],[.3,.5,2.,4.],[1.,1.,1.,.2]])
    sets = np.stack([w*d/(w*d).sum(1,keepdims=True) for d in draws])
    joint,independent,plug = r.estimates(w,y,draws)
    np.testing.assert_allclose(joint,np.mean([literal(z,y) for z in sets],axis=0),atol=1.e-14)
    np.testing.assert_allclose(independent,literal(sets.mean(0),y),atol=1.e-14)
    np.testing.assert_allclose(plug,literal(w,y),atol=1.e-14)
    assert np.max(abs(joint-independent))>1.e-5


def test_identical_distributions_and_count_ties():
    x,y = np.ones((128,5)),np.ones((128,6))
    w = r.kernel(r.distance(x,x[:7]),12)
    np.testing.assert_allclose(w,1/128)
    np.testing.assert_allclose(r.estimates(w,y,r.DRAWS),.5)
    y[:,2] = np.arange(128)
    np.testing.assert_allclose(r.estimates(w,y,r.DRAWS),.5,atol=1.e-14)


def test_scales_and_per_query_bandwidth():
    d2 = np.array([[0,1,6,3],[7,1,90,9]],float)
    raw = np.exp(-d2/np.array([[1.],[3.]]))
    np.testing.assert_allclose(r.kernel(d2,3),raw/raw.sum(1,keepdims=True))


def test_order_and_control_placement():
    rng = np.random.default_rng(16)
    x,y,q = [rng.poisson(1,(n,m)) for n,m in [(128,5),(128,6),(26,5)]]
    baseline = r.m.source.project(rng.uniform(.25,.75,size=(len(q),6)))
    pred = r.predict(x,y,q,baseline)
    assert pred.shape==(10,26,6) and r.NAMES[0]=='shared1037'
    np.testing.assert_allclose(pred.mean(1),.5,atol=1.e-13)
    for k,j in [(0,1),(3,.5),(4,2),(5,-1)]:
        np.testing.assert_allclose(pred[k],r.m.source.project(baseline+j*(pred[1]-pred[2])))
    np.testing.assert_allclose(pred[6],r.m.source.project(baseline+np.roll(pred[1]-pred[2],1,axis=0)))
    np.testing.assert_allclose(r.predict(x,y,q[::-1],baseline[::-1])[0,::-1],pred[0],atol=1.e-13)
