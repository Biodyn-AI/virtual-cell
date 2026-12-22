import numpy as np
import pytest

from scripts import systems_cd4_feedback as m


def test_reference_moments_follow_original_cells_with_ties():
    rng = np.random.default_rng(42)
    y = rng.integers(4,size=(3,128))
    order = m.masked.partition(3)
    pred = rng.uniform(size=(3,8,16,3))
    values = m.reference(y,order,pred)
    for i,ids in enumerate(order):
        for j,rows in enumerate(ids.reshape(8,16)):
            count = y[i,rows]
            target = np.sign(count[:,None]-count[None,:]).sum(1)/30
            error = pred[i,j]-pred[i,j].mean(0)-target[:,None]
            np.testing.assert_allclose(values[i,rows,:3],error,atol=2.e-15)
            for k,(a,b) in enumerate(zip(*np.triu_indices(3))):
                np.testing.assert_allclose(values[i,rows,k+3],error[:,a]*error[:,b],atol=2.e-15)
    with pytest.raises(ValueError):
        m.reference(y,order[:,::-1],pred)


def test_pooled_kernel_matches_scalar_sums_and_ignores_row_order():
    rng = np.random.default_rng(23)
    x,q = rng.normal(size=(11,4)),rng.normal(size=(7,4))
    same = np.arange(11)<4
    value = rng.uniform(size=(11,9))
    avg,fraction = m.smooth(x,q,same,value,1.5)
    for j,row in enumerate(q):
        w = np.exp(-np.linalg.norm(x-row,axis=1)**2/4.5)*(1+7*same)
        expected = (w@value+32*value.mean(0))/(w.sum()+32)
        np.testing.assert_allclose(avg[j],expected)
        assert fraction[j]==pytest.approx(w.sum()**2/((w@w)*len(x)))
    r = rng.permutation(len(x))
    permuted = m.smooth(x[r],q,same[r],value[r],1.5)
    np.testing.assert_allclose(permuted[0],avg)
    np.testing.assert_allclose(permuted[1],fraction)


def test_conditional_solve_matches_direct_kkt_system():
    rng = np.random.default_rng(43)
    err = rng.normal(size=(8,5,3))
    pred = rng.uniform(size=(8,3))
    gram = err.transpose(0,2,1)@err/5
    i,j = np.triu_indices(3)
    values = np.column_stack([err.mean(1),gram[:,i,j]])
    cols = m.feedback(values,np.ones(8),pred)
    for k,g in enumerate(gram):
        system = np.block([[g+.0005*np.eye(3),np.ones((3,1))],[np.ones((1,3)),np.zeros((1,1))]])
        w = np.linalg.solve(system,[0,0,0,1])[:3]
        np.testing.assert_allclose(cols[k,3:6],w)
        assert cols[k,6]==pytest.approx(w@pred[k])
        assert cols[k,8]==pytest.approx(w@(pred[k]-values[k,:3]))
    constant = m.feedback(np.zeros_like(values),np.ones(8),pred)
    np.testing.assert_allclose(constant[:,3:6],1/3)


def test_feature_constant_and_displaced_controls():
    rng = np.random.default_rng(44)
    x = rng.poisson(1,(2,128,6))
    y = rng.poisson(2,(2,128))
    q = [rng.poisson(1,(n,6)) for n in (21,23)]
    order = m.masked.partition(2)
    ref = m.reference(y,order,rng.uniform(size=(2,8,16,3)))
    pred = rng.uniform(size=(44,3))
    fields = m.profile(x,q,ref,pred)
    assert fields.shape==(44,65)
    np.testing.assert_allclose(fields[:,:6],np.broadcast_to(fields[:1,:6],(44,6)))
    assert not np.allclose(fields[:,13:39],fields[:,39:])
    with pytest.raises(ValueError):
        m.learn({},*m.previous.split(1),{'Miami':np.zeros(1)})
