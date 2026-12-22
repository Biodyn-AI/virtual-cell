"""Cross-check adaptation with unlabeled normalization cells."""
import numpy as np
import pytest
import torch

from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared
from scripts.repeat_five_context import Context
from scripts.repeat_five_press import adapt as split_train
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_five_background import loss, adapt, draw


def sample():
    torch.manual_seed(678)
    rng = np.random.default_rng(42)
    x = rng.integers(0,8,(9,128,5))
    y = rng.integers(0,11,(9,128,6))
    query = [rng.integers(2,27,(650+i,5)) for i in range(len(x))]
    return Shared(RankNet()), x, y, query


def test_recenter_only_measured_targets_and_compare_order():
    model, x, y, q = sample()
    x, y, b = [torch.as_tensor(z, dtype=torch.float64)
               for z in (x,y,np.stack([a[:24] for a in q]))]
    model.double()
    actual = loss(model, x, y, b)
    out, _ = model(torch.cat([x,b],1), y[:,:96])
    error = out[:,:32]-ranks(y[:,96:])[0]
    direct = (error-error.mean(1,keepdim=True)).square().mean()
    torch.testing.assert_close(actual,direct,rtol=0.,atol=1.e-14)
    torch.testing.assert_close(actual,loss(model,x,y,b.flip(1)),rtol=0.,atol=1.e-14)
    assert abs(actual.item()-loss(model,x,y,b*0).item())>1.e-7


def test_split_and_deletion_reproduce_exact_training_trajectories():
    model, x, y, q = sample()
    for arm in ('split','press'):
        expected = split_train(model,x,y,arm,49,steps=4,average_every=1)
        state = adapt(model,x,y,q,arm,49,steps=4,average_every=1)
        assert all(torch.equal(value,state[key]) for key,value in expected.items())


def test_draw_replays_distinct_cells_from_correct_people():
    q = [torch.arange(5*(648+i)).reshape(-1,5)+i*10000 for i in range(9)]
    ids = torch.tensor([2,4,0,8])
    a,b = [draw(q,ids,torch.Generator().manual_seed(11)) for _ in range(2)]
    assert a.shape==(4,640,5) and torch.equal(a,b)
    for i,person in enumerate(ids):
        assert len(torch.unique(a[i,:,0]))==640
        assert torch.isin(a[i,:,0],q[person][:,0]).all()


def test_extra_counts_and_shuffling_matter_and_context_updates():
    model,x,y,q = sample()
    options = dict(steps=2,average_every=1)
    original = y.copy()
    outcomes = [adapt(model,x,y,q,arm,12,**options) for arm in ('background','split','rotated')]
    for other in outcomes[1:]:
        assert any(not torch.equal(z,other[k]) for k,z in outcomes[0].items())
    context = Context(model)
    updated = adapt(context,x,y,q,'condition',12,**options)
    assert any(not torch.equal(z,updated[k]) for k,z in context.state_dict().items())
    np.testing.assert_array_equal(y,original)


def test_refuse_too_few_unlabeled_cells_or_extra_features():
    model,x,y,q = sample()
    for invalid in [q[:-1],[q[0][:639],*q[1:]],[np.ones((645,6)),*q[1:]]]:
        with pytest.raises(ValueError):
            adapt(model,x,y,invalid,'background',12)
