import numpy as np
import torch
from scripts import systems_division_horizons as h
from scripts import systems_division_horizons_verify as review


def test_reverse_walks_and_stopped_labels():
    obs=[(j,j) for j in range(17)]+[(9,99),(17,100)]
    keys=[0,4,8,12,16]
    edges=[(j,j+1) for j in range(16)]+[(1,0),(8,99),(16,100)]
    after=review.backwards(obs,edges,2,keys)
    np.testing.assert_equal(after,[1,2,-1,4,-1])
    status=np.array([0,2,1,0,1])
    np.testing.assert_equal(review.follow(status,after),h.targets(status,after))


def test_initial_losses_and_independent_logits():
    rng=np.random.default_rng(128)
    x=rng.normal(size=(27,45)).astype('f')
    y=rng.integers(-1,3,size=(27,4))
    y[:,0]=np.maximum(y[:,0],0)
    for mode in h.FITS:
        actual=h.loss(torch.zeros(27,8),torch.from_numpy(4*x[:,44]),torch.from_numpy(y),mode)
        assert abs(float(actual)-review.first_loss(x,y,mode))<2.e-6
    model=torch.nn.Sequential(torch.nn.Linear(45,40),torch.nn.SiLU(),torch.nn.Linear(40,24),
                              torch.nn.SiLU(),torch.nn.Linear(24,8))
    weights={'m_'+k:v.detach().numpy() for k,v in model.state_dict().items()}
    act=model(torch.from_numpy(x))[:,0].detach().numpy()
    np.testing.assert_allclose(review.network(x,'m',weights),2*np.tanh(act/2),atol=2.e-7)


def test_separate_static_and_recent_calculation():
    rng=np.random.default_rng(1035)
    x=np.abs(rng.normal(size=(6,30)))
    p=rng.random(6)
    raw=rng.normal(size=(6,97,2))
    n=np.arange(5,11)
    np.testing.assert_allclose(review.matrix(x,p,raw,n,2),h.inputs(x,p,raw,n,2),atol=1.e-6)


def test_batch_schedule_matches_frozen_draws():
    expected=h.schedule([3,5,12],2035)
    np.testing.assert_equal(review.draws([3,5,12],2035),expected)

