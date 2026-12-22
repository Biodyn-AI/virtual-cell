import numpy as np
from scipy.special import expit
from scipy.stats import logistic
import torch

from scripts.repeat_nci_mixture import (ARMS, GROWTH, ALERTS, model, parameters, objective, scale, combine,
                                         train, direct_classifiers)


def test_log_likelihood_and_event_at_boundary():
    torch.manual_seed(4)
    raw = torch.randn(4,9,dtype=torch.float64,requires_grad=True)
    target = torch.tensor([-1.,-.01,5.,.04],dtype=torch.float64)
    loss = objective(raw,target,'mixture')
    loss.backward()
    assert raw.grad.isfinite().all() and (raw.grad.abs().sum(0)>0).all()
    w,mu,sd = [z.detach().numpy() for z in parameters(raw,'mixture')]
    y = target.numpy()
    density = (w*logistic.pdf(y[:,None],loc=mu,scale=sd)).sum(1)
    ticks = np.array([-2.,-1.,-.5,0.,.5,1.,2.])
    cdf = (w[:,:,None]*expit((ticks-mu[:,:,None])/sd[:,:,None])).sum(1)
    exact = (-np.log(density)+np.square(cdf-(y[:,None]<=ticks)).sum(1)).mean()
    assert abs(exact-loss.item())<1.e-12
    assert abs(objective(raw,target,'mixture_likelihood').item()+np.log(density).mean())<1.e-12


def test_restricted_components_and_numerical_stability():
    x = torch.linspace(-60,60,90).reshape(10,9).requires_grad_()
    for arm,k in [('mixture',3),('mixture_no_low',2),('mixture_one',1)]:
        w,mu,sd = parameters(x,arm)
        assert w.shape==mu.shape==sd.shape==(10,k)
        torch.testing.assert_close(w.sum(1),torch.ones(10))
        assert torch.all(sd>=.05)
        if k>1: assert (mu[:,1:]>mu[:,:-1]).all()
        objective(x,torch.linspace(-300.,300.,10),arm).backward()
        assert x.grad.isfinite().all()


def test_quantiles_of_a_mixture_and_threshold_probabilities():
    rng = np.random.default_rng(413)
    raw = rng.normal(size=(4,9,9))
    start = np.arange(9)*10.
    summary = combine(raw,start,'mixture')
    w,mu,sd = [z.numpy() for z in parameters(torch.as_tensor(raw),'mixture')]
    median,prob = summary['mixture'],summary['probability']
    at = lambda v:(w*expit((v-mu)/sd)).sum(2).mean(0)
    np.testing.assert_allclose(at((median-start)[None,:,None]/10.),.5,atol=2.e-13,rtol=0.)
    np.testing.assert_allclose(at(-1.),prob,atol=2.e-14,rtol=0.)
    assert np.abs(median-summary['mixture_medians']).max()>.01
    np.testing.assert_allclose(combine(raw,start,'mixture_absolute')['mixture_absolute'],
                               start+10.*raw[:,:,3].mean(0))
    assert len(ARMS)==6 and len(GROWTH)==8 and len(ALERTS)==10


def test_scaling_uses_only_development_values_and_constant_columns():
    x=np.arange(100).reshape(10,10).astype(float)
    x[:,1]=2.
    z,q=scale(x,np.array([[1000.]*10]))
    assert q.shape==(1,10) and z.shape==x.shape and (z[:,1]==0.).all()
    np.testing.assert_allclose(q[0,1],np.arcsinh(998.))
    assert np.array_equal(scale(x,x)[0],z)


def test_paired_fits_reproduce_initial_and_batch_draws():
    rng=np.random.default_rng(0)
    x=rng.normal(size=(100,88))
    y=rng.normal(size=100)
    w=rng.dirichlet(np.ones(100))
    one=train(x,y,w,43201,steps=4,tail=2,every=1)
    two=train(x,y,w,43201,steps=4,tail=2,every=1)
    assert one[1]==two[1] and tuple(one[0])==ARMS
    net=model()
    for arm,state in one[0].items():
        net.load_state_dict(state)
        assert all(torch.equal(v,two[0][arm][k]) for k,v in state.items())


def test_direct_comparisons_include_constant_and_check_neural_inputs():
    rng=np.random.default_rng(501)
    x=rng.normal(size=(500,88))
    y=rng.standard_normal(500)
    w=rng.dirichlet(np.ones(500))
    controls=direct_classifiers(x,y,w,x[:7],trees=3,iterations=(2,3))
    assert len(controls)==5 and all(v.shape==(7,) and v.min()>=0 and v.max()<=1 for v in controls.values())
    np.testing.assert_allclose(controls['mixture_constant'],w@(y<=-1.))
