"""Check both the acquisition simulator and the matched control."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, simulate
from scripts.repeat_five_range import measure, perturb, train


def test_conditional_mean_and_support():
    counts = torch.tensor([0.,2.,5.,4.,8.,3.]).expand(100000,-1)
    rate = torch.tensor([8.,.25,4.,1.,.125,2.])
    ambient = torch.tensor([0.,0.,.5,0.,.1,1.])
    torch.manual_seed(46)
    obs = measure(counts, rate, ambient)
    assert torch.equal(obs, obs.round()) and torch.all(obs>=0)
    assert torch.all(obs[:,0]==0) and torch.all(obs[:,1]<=2) and torch.all(obs[:,2]>=5)
    assert torch.all(obs[:,3]==4)
    torch.testing.assert_close(obs.mean(0),counts[0]*rate+ambient,rtol=0.,atol=.055)


def test_control_reproduces_original_draw_and_preserves_rng():
    x,y = torch.ones(8,256,5),torch.ones(8,256,6)*4.
    for step in (0,1,2):
        seed = 127+step
        torch.manual_seed(seed)
        expected = simulate(x,y,step)
        state = torch.get_rng_state()
        actual = perturb(x,y,step,seed,'narrow')
        assert torch.equal(state,torch.get_rng_state())
        assert all(torch.equal(a,b) for a,b in zip(expected,actual,strict=True))
        a,b = perturb(x,y,step,seed,'wide')
        assert a.shape==x.shape and b.shape==y.shape
        if not step:
            assert torch.equal(a,x) and torch.equal(b,y)
        else:
            assert torch.any(a>x) and torch.any(b>y)
    with pytest.raises(ValueError):
        perturb(x,y,1,123,'unknown')


def test_episode_matching_and_deterministic_training():
    rng = np.random.default_rng(42)
    x,y = [rng.integers(0,20,(12,256,k)) for k in (5,6)]
    owners = np.arange(12)%9
    site = np.array(['one']*9)
    mass = np.ones(9)/9
    model = Shared(RankNet())
    states = []
    histories = []
    for mode in ('narrow','wide','wide'):
        trace = []
        states.append(train(deepcopy(model),x,y,site,mass,owners,11,mode,
                            steps=4,tail=2,every=1,trace=trace))
        histories.append(trace)
    assert len(set(histories[0]))==4 and histories[0]==histories[1]==histories[2]
    assert all(torch.equal(v,states[2][k]) for k,v in states[1].items())
    assert any(not torch.equal(v,states[0][k]) for k,v in states[1].items())
