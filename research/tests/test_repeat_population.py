import numpy as np
import torch

from scripts.repeat_population import local_errors, local_terms, corrected
from scripts.repeat_surface_network import GRID


def test_local_folds_do_not_contain_the_cells_being_predicted():
    class Monitor:
        def __call__(self,ref,x):
            assert ref.shape[1] == 112 and x.shape[1] == 16
            assert not (ref[:,:,0,None]==x[:,None,:,0]).any()
            return (x[...,0,None,None]/128).expand(-1,-1,7,64)
    ref = torch.arange(128,dtype=torch.float32)[None,:,None].expand(-1,-1,27)
    errors = local_errors([Monitor(),Monitor()],ref)
    expected = (np.arange(128)[:,None]<=GRID[None,:-1])-np.arange(128)[:,None]/128
    np.testing.assert_allclose(errors[:,2],expected)
    assert errors.shape==(128,7,64)


def test_local_terms_zero_for_perfect_calibration_and_no_leakage_across_cells():
    rng = np.random.default_rng(42)
    query = rng.poisson(12,size=(30,20))
    x = rng.poisson(5,size=(128,20))
    base = np.sort(rng.random((30,7,64)),axis=-1)
    errors = np.zeros((128,7,64))
    terms = local_terms(x,query,base,errors)
    assert len(terms)>=3 and all(np.allclose(t,0) for t in terms.values())
    errors[:,3] = 1
    other = local_terms(x,query,base,errors)
    assert any(np.abs(t).max()>0 for t in other.values())
    changed = corrected(base,other,{k:3. for k in other})
    assert np.all(np.diff(changed,axis=-1)>=0) and changed.min()>=0 and changed.max()<=1
    np.testing.assert_allclose(corrected(base,other,{k:0. for k in other}),base,atol=5.e-8)
