import numpy as np
import pytest
import torch

from scripts.repeat_antibody import crossfit, similarities, columns, fit, correct
from scripts.repeat_surface_network import GRID


def test_each_reference_cell_is_hidden_during_its_prediction():
    class ReferenceMean:
        def __call__(self,ref,visible):
            for train,test in zip(ref,visible):
                assert set(train[:,0].tolist()).isdisjoint(test[:,0].tolist())
            return torch.zeros((len(ref),visible.shape[1],7,64))+.25

    ref = torch.arange(128).float().reshape(1,-1,1).expand(1,-1,27)
    predictions,errors = crossfit([ReferenceMean()],ref)
    assert predictions.shape==(128,7,64)
    expected = (np.arange(128)[:,None]<=GRID[:-1])-.25
    np.testing.assert_array_equal(errors[:,3],expected)


def test_reference_neighborhoods_are_equivariant_and_preserve_constant_residuals():
    rng = np.random.default_rng(16)
    x,q = rng.poisson(5,size=(128,20)),rng.poisson(7,size=(31,20))
    ref,query = [np.sort(rng.random((n,7,64)),axis=-1) for n in (128,31)]
    err = rng.normal(size=ref.shape)
    actual = similarities(x,q,ref,query,err)
    inv = similarities(x[::-1],q[::-1],ref[::-1],query[::-1],err[::-1])
    zero = similarities(x,q,ref,query,np.ones_like(err))
    for k in actual:
        assert actual[k].shape==query.shape
        np.testing.assert_allclose(actual[k],inv[k][::-1],atol=1.e-10)
        np.testing.assert_allclose(zero[k],0,atol=1.e-10)


def test_weights_pool_acquisitions_equally_and_retain_shared_shrinkage():
    small = np.tile(np.array([[.25,.04],[.04,1.]]),(7,1,1))
    other = small.copy()
    other[1,0,1] = other[1,1,0] = -.12
    first = fit(['k'],{'one':[small]*5,'two':[other]})
    second = fit(['k'],{'one':[small],'two':[other]*8})
    np.testing.assert_allclose(first['k'],second['k'])
    assert first['k'][1]<first['k'][0] and first['k'][1]>-.16
    with pytest.raises(ValueError):
        fit(['k'],{'one':[small]})


def test_projected_predictions_monotone_and_input_keys_checked():
    shape = 31,7,64
    array = np.ones(shape)*.45
    change = np.broadcast_to(np.linspace(1.,-1.,64),shape)
    estimate = correct(array,{'change':change},{'change':[1.]*7})
    assert estimate.min()>=0 and estimate.max()<=1 and estimate.dtype==np.float32
    assert (np.diff(estimate,axis=-1)>=0).all()
    with pytest.raises(ValueError):
        correct(array,{'change':change},{'other':[1.]*7})


def test_three_dimensional_column_shapes_and_initial_weights():
    rng = np.random.default_rng(42)
    query = rng.poisson(4,(31,20))
    x = rng.poisson(4,(128,20))
    ref = np.sort(rng.random((128,7,64)),axis=-1)
    names = ('consensus','depth_corrected','marker','continued','spectrum_marker','large_mean',
             'context','contrast','thinning','background','kumo')
    field = {k:np.sort(rng.random((31,7,64)),axis=-1) for k in names}
    start,terms = columns(field,x,query,ref,ref-.5)
    np.testing.assert_allclose(start,.55*field['consensus']+.45*field['marker'])
    assert len(terms)>20 and all(t.shape==start.shape for t in terms.values())
