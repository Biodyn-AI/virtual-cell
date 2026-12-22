"""Small direct cell-pair calculations before optimization."""
import numpy as np
import pytest
from scripts import repeat_percentile_monotone as m
from scripts.repeat_percentile_cell_weights import BASE
from scripts.repeat_percentile_score import percentile
from scripts.repeat_percentile_deploy import estimate
from scripts.repeat_percentile_projection import project


def naive(score,truth,flag):
    n=len(score)
    out=np.zeros((2,flag.shape[1],2,2,65))
    def mass(i):
        s=np.clip(.5+(score[i]-.5)*n/(n-1),0,1)*32
        a=int(s)
        return [(a,1-(s-a)),(min(a+1,32),s-a)]
    for i in range(n):
        for j in range(n):
            if i==j:
                continue
            for a,x in mass(i):
                for b,y in mass(j):
                    for k in range(flag.shape[1]):
                        w=x*y/(n-1)
                        event=1. if truth[i]>truth[j] else .5 if truth[i]==truth[j] else 0.
                        out[:,k,flag[i,k],flag[j,k],32+a-b]+=np.array([w,event*w])
    return out


def artificial():
    rng=np.random.default_rng(515)
    people={}
    held=rng.uniform(size=(3,4,128,6))
    for j in range(3):
        y=rng.poisson(1.7,(128,6))
        held[j,3]=np.vstack([percentile(block) for block in np.split(y,4)])
        people[str(j)]=dict(x=rng.poisson(2.,(128,6)),y=y,query=rng.integers(1,8,(50,6)),
                            ids=np.arange(128,178),ref=np.arange(128),
                            forecasts=rng.uniform(size=(71,50,6)),labels=np.array(BASE))
    return people,held


def test_pair_counts_and_ties():
    score=np.array([0.,.21,.48,.51,.5,1.])
    y=np.array([1,1,1,0,9,0])
    flags=np.array([[0,1],[0,0],[1,1],[0,0],[1,0],[0,1]])
    raw=m.pair_counts(score,y,flags)
    np.testing.assert_allclose(raw,naive(score,y,flags),atol=1.e-13)
    np.testing.assert_allclose(raw[0].sum((1,2,3)),6)
    np.testing.assert_allclose(raw[1].sum((1,2,3)),3)
    curves=m.curves(raw)
    assert curves.shape==(3,2,2,65)
    np.testing.assert_allclose(curves+curves.transpose(0,2,1,3)[:,:,:,::-1],1.)
    assert np.min(np.diff(curves,axis=-1))>=-1.e-14
    np.testing.assert_allclose(curves[0,0,0],curves[0,1,1])


def test_exact_query_sum_and_monotonicity():
    rng=np.random.default_rng(515)
    s=rng.uniform(size=15)
    c=rng.integers(0,2,(15,4))
    maps=m.curves(m.pair_counts(s,rng.integers(0,5,len(s)),c))
    u=m.expectation(s,c,maps)
    z=np.clip(.5+(s-.5)*15/14,0,1)*32
    mass=np.maximum(0,1-abs(z[:,None]-np.arange(33)))
    difference=32+np.subtract.outer(np.arange(33),np.arange(33))
    flags=np.column_stack([np.zeros(len(s),int),c])
    for j in range(5):
        h=np.array([[mass[i]@maps[j,flags[i,j],flags[k,j]][difference]@mass[k]
                     for k in range(len(s))] for i in range(len(s))])
        np.testing.assert_allclose(np.diag(h),.5)
        np.testing.assert_allclose(h+h.T,1.)
        np.testing.assert_allclose(u[:,j],h.mean(1))
    np.testing.assert_allclose(u.mean(0),.5)
    np.testing.assert_allclose(project(u),u,atol=2.e-13)
    assert np.all(np.diff(u[np.argsort(s),0])>=-1.e-13)


def test_context_median_uses_visible_only():
    x=np.arange(128*6).reshape(128,6)
    q=np.zeros((9,6),int)
    r,t=m.contexts(x,q)
    z=np.vstack((x,q))
    cols=[z.sum(1)]
    for j in range(6):
        cols.append(np.log1p(z[:,j])-np.log1p(np.delete(z,j,axis=1).mean(1)))
    v=np.column_stack(cols)
    np.testing.assert_array_equal(np.vstack((r,t)),v>np.median(v,axis=0))


def test_box_fit_shrinkage_and_controls():
    g=np.eye(16)
    g[0,1:]=g[1:,0]=np.array([-.31,.4,-.92]+[-.01]*12)
    g[0,0]=4.
    slopes=m.fit(g)
    wanted=np.clip(-g[0,1:]/1.25,0,.5)
    assert slopes.shape==(6,15)
    for k,selected in enumerate([[0],range(1,8),[0,1],[0,2,3,4,5,6,7],[0,*range(8,15)],range(8)]):
        np.testing.assert_allclose(slopes[k,selected],wanted[list(selected)],atol=1.e-11)
        np.testing.assert_array_equal(np.delete(slopes[k],selected),0.)
    np.testing.assert_array_equal(m.fit(np.zeros_like(g)),0)
    with pytest.raises(ValueError):
        m.fit(g[:-1])


def test_context_can_reverse_order_for_identical_scores():
    s=np.full(32,.5)
    flag=(np.arange(32)%2)[:,None]
    curves=m.curves(m.pair_counts(s,flag[:,0],flag))
    pair=m.expectation(s,flag,curves)
    np.testing.assert_allclose(pair[:,0],.5)
    assert np.min(pair[1::2,1])>np.max(pair[::2,1])


def test_pipeline_zero_adjustment_and_input_checks():
    people,held=artificial()
    packets=[dict(d,held=h[[0,2]]) for d,h in zip(people.values(),held,strict=True)]
    w=np.r_[np.ones(71)/71,np.zeros(122)]
    theta=np.zeros(8)
    np.testing.assert_allclose(m.predict(packets,w,theta),estimate(packets,w),atol=1.e-12)
    with pytest.raises(ValueError):
        m.predict(packets,w,np.ones(8))
    packets[0]['outcome']=0
    with pytest.raises(ValueError):
        m.predict(packets,w,theta)
