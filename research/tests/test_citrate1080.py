import numpy as np
import pytest
from scripts.citrate1080 import precursor, constrained, transfer


def test_uniform_position_deletion():
    x=np.eye(4)
    np.testing.assert_allclose(precursor(x),[[1,0,0],[1/3,2/3,0],[0,2/3,1/3],[0,0,1]])


def test_mass_and_naive_independent_addition():
    rng=np.random.default_rng(1080)
    a=rng.dirichlet(np.ones(3),30)
    b=rng.dirichlet(np.ones(5),30)
    for m in [np.linspace(.01,.9,30),1.-a[:,0]*b[:,0]]:
        pred,scale=constrained(a,b,m)
        assert np.min(pred)>=0
        np.testing.assert_allclose(pred.sum(1),m,atol=1.e-12)
        for i,k in enumerate(scale):
            first=a[i]*k
            first[0]+=1-k
            second=b[i]*k
            second[0]+=1-k
            np.testing.assert_allclose(np.convolve(first,second)[1:],pred[i],atol=1.e-12)
    np.testing.assert_allclose(scale,1.)


def test_recipient_label_barrier_and_identity():
    with pytest.raises(ValueError):
        transfer({},dict(Texas=None,Michigan=None),'Michigan')
    rng=np.random.default_rng(123)
    from scripts.citrate1056 import packet
    x=np.hstack([rng.dirichlet(np.ones(j),8) for j in [4,5,6]*2])
    ref=rng.dirichlet(np.ones(6),8)
    m=np.linspace(.1,.8,8)
    p=packet(x,x,m,m,ref,np.arange(8))
    predictions=transfer(dict(Texas=p,Michigan=p),dict(Michigan=ref*m[:,None]),'Texas')
    np.testing.assert_allclose(predictions['dilution1080'],ref*m[:,None],atol=1.e-12)
