"""Cross-fit from raw unadapted weights without using held labels."""
import numpy as np
import pytest
import torch

from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared
from scripts.repeat_five_press import adapt
from scripts.repeat_five_refits import METHODS, inputs, refit, forecast, validate
from scripts.repeat_five_rotations import rank32


def sample():
    rng = np.random.default_rng(42)
    x,y = [rng.integers(0,20,(8,128,k)) for k in (5,6)]
    q = [rng.integers(0,20,(10+i,5)) for i in range(len(x))]
    return x,y,q


def test_reproduce_original_adaptation_on_128():
    x,y,_ = sample()
    parent = Shared(RankNet())
    for arm in ('split','press'):
        args = dict(steps=4,average_every=1)
        expected = adapt(parent,x,y,arm,38102,**args)
        net = refit(parent,x,y,arm,38102,**args)
        assert all(torch.equal(value,net.state_dict()[key]) for key,value in expected.items())


def test_complete_forecast_unchanged_under_sentinel_labels():
    x,y,q = sample()
    torch.manual_seed(12)
    starters = {key:[Shared(RankNet()),Shared(RankNet())] for key in ('matched','narrow','wide')}
    modified = y.copy()
    modified[:,64:96,:] = 1000000
    def issue(labels):
        args = inputs(x,labels,q,2)
        assert args[1].shape==(8,96,6) and args[1].max()<20
        return forecast(starters,*args,steps=2,average_every=1,trees=2)
    a = issue(y)
    np.testing.assert_array_equal(a,issue(modified))
    assert a.shape==(8,len(METHODS),32,6) and len(METHODS)==10
    assert len(set(m.tobytes() for m in a.transpose(1,0,2,3)))==10
    validate(a,rank32(y[:,64:96]),y[:,64:96])


def test_reject_mismatch_and_unavailable_cells():
    x,y,q = sample()
    for block,panels in ((-1,q),(4,q),(0,q[:-1])):
        with pytest.raises(ValueError):
            inputs(x,y,panels,block)
    out = np.full((8,10,32,6),.5)
    target = rank32(y[:,:32])
    with pytest.raises(ValueError):
        validate(out,target+.1,y[:,:32])
    out[3,4,0,2] += .02
    with pytest.raises(ValueError):
        validate(out,target,y[:,:32])
