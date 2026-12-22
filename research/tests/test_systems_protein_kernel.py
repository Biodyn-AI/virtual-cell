from dataclasses import replace

import numpy as np
from scipy import sparse
import pytest

from vhcell.systems_protein_kernel import (
    Design, GeneView, covariance, estimate, similarity, fit, MODES,
)


def toy():
    rng=np.random.default_rng(970)
    signals=rng.normal(size=(3,14))
    quality=np.array([.1,.5,.9])
    basis=similarity(signals,quality)
    return Design(shared=[rng.normal(size=(14,4))*.1 for i in range(3)],
                  context=[rng.normal(size=(14,5))*.1 for i in range(3)],
                  biology=[sparse.csr_matrix(rng.normal(size=(14,7))*.1) for i in range(3)],
                  similarity=basis,positions=[np.arange(12),np.arange(1,14),np.arange(14)])


def test_positive_similarity_and_covariance_dense_oracle():
    d=toy()
    assert np.linalg.eigvalsh(d.similarity).min()>-1.e-12
    np.testing.assert_allclose(d.similarity.diagonal(),1.,atol=1.e-12)
    def block(i,j):
        a,b=d.positions[i],d.positions[j]
        return d.shared[i][a]@d.shared[j][b].T+d.similarity[i,j]*(
               d.context[i][a]@d.context[j][b].T+(d.biology[i][a]@d.biology[j][b].T).toarray())
    kernel=np.block([[block(i,j) for j in range(2)] for i in range(3)])
    vec=np.random.default_rng(717).normal(size=25)
    operator,diag,predict=covariance(d)
    np.testing.assert_allclose(diag,kernel[:25].diagonal(),atol=1.e-13)
    np.testing.assert_allclose(operator(vec),kernel[:25]@vec,atol=1.e-13)
    np.testing.assert_allclose(predict(vec),kernel[25:]@vec,atol=1.e-13)
    sigma=np.repeat([.07,.2],[12,13])
    for count in (1,6):
        w=np.ones(25)
        for _ in range(count):
            coef=np.linalg.solve(kernel[:25]+np.diag(sigma**2/w),vec)
            w=1./np.sqrt(1.+((vec-kernel[:25]@coef)/(.6*sigma))**2)
        actual,trace=estimate(d,vec,sigma,count)
        np.testing.assert_allclose(actual,kernel[25:]@coef,atol=1.e-8)
        assert len(trace)==count and max(trace)<1.e-6


def test_order_of_donors_invariant():
    d=toy()
    v=np.linspace(-.4,.4,25)
    sigma=np.linspace(.05,.2,25)
    actual,_=estimate(d,v,sigma)
    order=[1,0,2]
    donor=np.r_[12:25,0:12]
    e=Design(*[[x[i] for i in order] for x in (d.shared,d.context,d.biology)],
             d.similarity[order][:,order],[d.positions[i] for i in order])
    other,_=estimate(e,v[donor],sigma[donor])
    np.testing.assert_allclose(actual,other,atol=1.e-8)


def views():
    rng=np.random.default_rng(714)
    n=72
    keys='reliability conservative responsive strong_prior mean_only no_shared daily_clock uncorrected assembly asm_free transit no_age no_competition no_crowding recent constant_protein'.split()
    answer=[]
    for i in range(3):
        base=rng.normal(size=n)
        forecast={k:base*.14+rng.normal(scale=.03,size=n) for k in keys}
        mask=np.arange(n)%5!=1
        kwargs=dict(mask=mask,y=np.where(mask,.2*base+rng.normal(scale=.06,size=n),np.nan)) if i<2 else {}
        answer.append(GeneView(base,np.ones(n,bool),forecast,.4,**kwargs))
    annotation=rng.normal(size=(n,8))
    graph=sparse.csr_matrix(rng.normal(size=(n,12)))
    chrom=(np.arange(n)%6).astype(str)
    return answer,annotation,graph,chrom


def test_prior_fallback_and_no_transit_dependency():
    data,annotation,graph,chrom=views()
    reference,_=fit(data,annotation,graph,chrom,'no_transit')
    for s in data:
        for name in ('transit','no_age','no_competition','no_crowding','recent','constant_protein'):
            s.forecast[name]*=1000.
    replay,_=fit(data,annotation,graph,chrom,'no_transit')
    np.testing.assert_array_equal(reference,replay)
    prior,_=fit(data,annotation,graph,chrom,'prior')
    np.testing.assert_array_equal(prior,.5*(data[-1].forecast['reliability']+data[-1].forecast['transit']))


def test_reject_held_protein_and_incomplete_masks():
    data,annotation,graph,chrom=views()
    for mode in MODES:
        f,trace=fit(data,annotation,graph,chrom,mode)
        assert f.shape==data[-1].valid.shape and np.isfinite(f).all()
        assert max(trace,default=0.)<1.e-6
    with pytest.raises(ValueError):
        fit(data[:2]+[data[0]],annotation,graph,chrom,'hierarchical')
    with pytest.raises(ValueError):
        fit([replace(data[0],mask=None),*data[1:]],annotation,graph,chrom,'hierarchical')
    absent=replace(data[-1],valid=np.arange(len(chrom))%2==0)
    run,_=fit([*data[:2],absent],annotation,graph,chrom,'hierarchical')
    assert not run[~absent.valid].any()
