import numpy as np
import pytest
from scipy import sparse
from scripts.systems_signaling_check_structure import split, normalize


def test_signed_normalization_and_graph_reconstruction_match_dense_solve():
    raw=np.array([[0,1,1,0],[0,0,0,0],[1,0,0,-2],[0,-4,2,1]],float)
    graph=normalize(sparse.csr_matrix(raw))
    s=raw/np.maximum(abs(raw).sum(1,keepdims=True),1)
    np.testing.assert_array_equal(graph.toarray(),s)
    a=np.array([[.4,-.1],[.3,.7],[.1,0],[0,-.01]])
    p=np.array([[.4,.2],[0,.8],[.8,0],[0,.6]])
    activity,drive,lag,bound=split(graph,a,p,[0,1])
    assert bound<1e-12
    np.testing.assert_allclose(activity.sum(2),a,atol=2e-13)
    for i in range(2):
        z=.7*s@a[:,i]+.12*p[:,i]
        np.testing.assert_allclose(drive[:,i],z,atol=1e-15)
        d=np.divide(np.tanh(z),z,where=z!=0,out=np.ones_like(z))
        d[:2]=0
        residual=a[:,i]-np.tanh(z)
        residual[:2]=0
        np.testing.assert_allclose(lag[:,i],residual,atol=1e-15)
        rhs=np.column_stack([np.diag(a[:,i])[:,:2],.12*p[:,i]*d,residual])
        truth=np.linalg.solve(np.eye(4)-.7*d[:,None]*s,rhs)
        np.testing.assert_allclose(activity[:,i,:],truth,atol=2e-13)


def test_empty_graph_and_refusal_of_bad_rows():
    a=np.zeros((4,2))
    empty=sparse.csr_matrix((4,4))
    c,z,r,b=split(empty,a,a,[1,3])
    assert not c.any() and not z.any() and not r.any() and b==0
    with pytest.raises(ValueError):
        split(empty,a,a,[1,1])
    with pytest.raises(ValueError):
        split(2*sparse.eye(4),a,a,[1,2])
    with pytest.raises(ValueError):
        split(empty,a,a*np.nan,[1,2])
