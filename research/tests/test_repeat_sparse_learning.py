"""Only the seven common markers can enter a query, even during historical training."""
import numpy as np
import pytest
import torch

from scripts.repeat_sparse_learning import ALL, EXTRA, SEEN, PREDICT, Sparse, split, fit
from scripts.repeat_sparse_keys import INPUTS,TARGETS


def test_marker_order_and_no_hidden_input_path():
    assert tuple(ALL[j] for j in SEEN)==INPUTS
    assert tuple(ALL[j] for j in PREDICT)==TARGETS
    assert sorted([*SEEN,*PREDICT,*EXTRA])==list(range(27))
    sample = torch.randint(0,20,(3,256,27)).float()
    ref,q,y,aux = split(sample)
    assert ref.shape==(3,128,13) and q.shape==(3,128,7)
    assert y.shape==(3,128,6) and aux.shape==(3,128,14)
    sample[:,128:,PREDICT] = 100.
    sample[:,:,EXTRA] = 100.
    newer = split(sample)
    torch.testing.assert_close(newer[0],ref)
    torch.testing.assert_close(newer[1],q)
    assert (newer[2]!=y).all()
    assert not torch.equal(newer[3],aux)


def test_same_model_on_reference_permutations_and_separate_queries():
    torch.manual_seed(4)
    model = Sparse()
    ref,q,_,_ = split(torch.randint(0,120,(2,256,27)).float())
    full,hidden = model(ref,q)
    assert full.shape==(2,128,6,64)
    assert hidden.shape==(2,128,14)
    assert full.min()>=0 and full.max()<=1 and full.diff().min()>=-1.e-6
    part,_ = model(ref[:,torch.randperm(128)],q[:,:7])
    torch.testing.assert_close(part,full[:,:7],atol=2.e-6,rtol=2.e-5)
    with pytest.raises(ValueError):
        model(ref,q[:,:,:6])
    with pytest.raises(ValueError):
        model(ref[:,:,:12],q)


def test_matched_learning_step():
    panels = {'Oxford-1':np.arange(256*27).reshape(256,27)%30}
    paired = fit(panels,'stable',steps=2,batch=1,device='cpu')
    assert set(paired)=={'direct','auxiliary'}
    assert any(not torch.equal(paired['direct'][k],paired['auxiliary'][k])
               for k in paired['direct'] if k.startswith('project'))
    for state in paired.values():
        model = Sparse()
        model.load_state_dict(state)
        assert all(torch.isfinite(v).all() for v in state.values())
