import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from scipy.stats import rankdata

from scripts.repeat_five_schedule import labels, errors, choose, estimate
from scripts.repeat_five_ordinal import Ordinal
from scripts.repeat_five_continuous import Extended


def test_tied_ranks_adjusted():
    rng=np.random.default_rng(42)
    counts=rng.integers(0,5,(2,32,6))
    mid=(rankdata(counts,method='average',axis=1)-.5)/32
    expected=.5+(mid-.5)*767*32/(31*768)
    np.testing.assert_allclose(labels(torch.tensor(counts).double()),expected,atol=1.e-14)
    with pytest.raises(ValueError):labels(torch.ones(2,128,6))


def test_cross_products_and_rotation():
    rng=np.random.default_rng(2)
    truth=rng.random((3,32,6))
    x=rng.random((6,3,32,6))
    g=errors(x,truth)
    for k,target in enumerate((truth,truth[:,np.r_[31,:31]])):
        loss=np.mean((x-target)**2,axis=(1,2,3))
        np.testing.assert_allclose(g[k].diagonal(),loss,atol=1.e-13)
        np.testing.assert_allclose(g[k,3,1],((x[3]-target)*(x[1]-target)).mean())


def test_optimum_against_generic_solver():
    rng=np.random.default_rng(495)
    for n in (1,5,20):
        x=rng.normal(size=(6,n))
        g=x@x.T/n
        w,err=choose(g)
        def objective(a):return a@g@a+.00001*(a@a)
        ref=minimize(objective,np.ones(6)/6,bounds=[(0.,1.)]*6,
                     constraints=dict(type='eq',fun=lambda a:a.sum()-1.),tol=1.e-12)
        assert ref.success and err<1.e-10 and abs(objective(w)-ref.fun)<1.e-10
    w,_=choose(np.zeros((6,6)))
    np.testing.assert_allclose(w,np.ones(6)/6)


def test_held_counts_do_not_affect_predictions():
    torch.manual_seed(7)
    a=[Ordinal().double() for _ in range(2)]
    b=[Extended().double() for _ in range(2)]
    x=torch.randint(0,23,(4,128,5)).double()
    y=torch.randint(0,36,(4,128,6)).double()
    held=np.array([1,3])
    p,stats=estimate(a,b,x,y[:,:96],held)
    assert p.shape==(2,32,6) and stats['mass']<1.e-11
    np.testing.assert_allclose(p.mean(1),.5,atol=1.e-12)
    y[:,96:]=torch.nan
    q,_=estimate(a,b,x,y[:,:96],held[::-1].copy())
    np.testing.assert_allclose(p,q[::-1],atol=1.e-12)
    with pytest.raises(ValueError):estimate(a,b,x,y,held)


def test_repeated_or_malformed_rows():
    with pytest.raises(ValueError):errors(np.zeros((5,2,32,6)),np.zeros((2,32,6)))
    with pytest.raises(ValueError):choose(np.eye(5))
    with pytest.raises(ValueError):choose(-np.eye(6))
