import numpy as np
import pytest
from scipy.spatial.distance import cdist

from scripts import systems_protein_cd8 as fit


def test_neighbors_include_exact_boundary_fractions():
    x=np.arange(100.)[:,None]
    y=np.cos(x[:,0])
    q=np.array([[8.],[20.5],[39.5],[99.]])
    out=fit.neighbors(x,y,q)
    reference=[]
    for d in cdist(q,x):
        line=[]
        for k in fit.K:
            cut=np.sort(d)[k-1]
            strict=d<cut
            mass=strict+(d==cut)*(k-strict.sum())/(d==cut).sum()
            line.append(mass@y/k)
            weights=mass/np.maximum(d,.1)
            line.append(weights@y/weights.sum())
        reference.append(line)
    np.testing.assert_allclose(out,reference,atol=1.e-13)


def test_tied_rank_expectation_literal():
    rng=np.random.default_rng(42)
    p=rng.dirichlet(np.ones(9),23)
    values=np.cumsum(p,axis=1)[:,:-1]
    expected=fit.distribution(values)
    literal=p@(np.tril(np.ones((9,9)),-1)+np.eye(9)/2)@p.mean(0)
    np.testing.assert_allclose(literal,expected[:,0],atol=1.e-13)
    assert np.min(expected[:,1:])>=0
    with pytest.raises(ValueError):
        fit.distribution(values[:,::-1])


def test_conditional_representations_and_signed_profiles():
    rng=np.random.default_rng(789)
    x=rng.poisson(1.7,(3,128,6))
    y=rng.poisson(1.9,(3,128))
    query=[rng.poisson(1.2,(n,6)) for n in (10,15,12)]
    records=fit.base(x,y,query,112)
    assert len(records)==3
    for (p,z),q in zip(records,query,strict=True):
        assert p.shape==(len(q),len(fit.BASE))
        assert np.isfinite(z).all() and z.shape[1]==fit.WIDTH
        np.testing.assert_allclose(p.mean(0),.5,atol=1.e-12)
        np.testing.assert_allclose(z.mean(0),0.,atol=1.e-12)
    train=np.stack([fit.moments(records,[q[:,0] for q in query])]*4)
    coeff,proof=fit.solver(train)
    assert coeff.shape==(len(fit.ADD),len(fit.BASE)+fit.WIDTH)
    assert all(r['upper']-r['lower']<1.e-7 for r in proof.values())
    assert np.all(coeff[:,:len(fit.BASE)]>=0.)
    np.testing.assert_allclose(coeff[:,:len(fit.BASE)].sum(1),1.,atol=1.e-13)
    final=fit.assemble(records,coeff,np.full(sum(map(len,query)),.5))
    assert final.shape==(37,len(fit.NAMES))


def test_exclusion_and_no_cross_block_rank_leakage():
    rng=np.random.default_rng(699)
    x=rng.poisson(1.3,(3,128,6))
    y=rng.poisson(2.4,(3,128))
    a=fit.split(x,y,1)
    y[:,32:64]+=100
    b=fit.split(x,y,1)
    for i in range(3):
        np.testing.assert_array_equal(a[i],b[i])
    np.testing.assert_array_equal(np.asarray(a[3])+100,b[3])
    with pytest.raises(ValueError):
        fit.split(x,y,5)
