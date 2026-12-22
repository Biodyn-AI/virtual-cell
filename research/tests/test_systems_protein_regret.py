"""Artificial inputs. No historical protein query outcomes."""
import numpy as np
import pytest
import torch

from scripts import systems_protein_regret as model
from scripts import systems_protein_regret_replay as runner


def fake(seed=43,n=32):
    rng=np.random.default_rng(seed)
    q=rng.integers(0,200,(n,5))
    p=rng.dirichlet(np.ones(64),size=n)
    state=np.repeat(p[None],6,axis=0)
    logits=torch.as_tensor(rng.normal(size=(6,n,6,16)))
    bins=runner.ordinal.balance(logits).numpy()
    estimates,variance=runner.build(bins,state)
    target=rng.random((n,6))
    return q,estimates,p,variance,target


def test_reconstruction_and_features():
    q,estimates,p,variance,_=fake()
    assert estimates.shape==(18,32,6)
    np.testing.assert_allclose(estimates.mean(1),.5,atol=1.e-12)
    z=model.features(q,estimates,p,variance)
    assert z.shape==(32,6,80)
    np.testing.assert_allclose(z.mean(0),0.,atol=1.e-13)
    np.testing.assert_allclose(z[:,:,0],estimates[3]-.5,atol=1.e-13)
    expected=estimates[np.arange(18)!=3]-estimates[3]
    np.testing.assert_allclose(z[:,:,1:18],expected.transpose(1,2,0),atol=1.e-13)
    cov=np.stack([np.cov(model.BITS.T,aweights=r,ddof=0) for r in p])
    np.testing.assert_allclose(z[:,:,68:74],4*(cov-cov.mean(0)),atol=1.e-13)
    np.testing.assert_allclose(estimates[15],.5+.5*(p-p.mean(0))@model.BITS,atol=1.e-12)


def test_rotated_response_moments():
    q,estimates,p,v,y=fake()
    gram,rotated,directions=runner.moments(q,estimates,p,v,y)
    z=model.features(q,estimates,p,v)
    for m in range(6):
        right=y[:,m]-estimates[3,:,m]
        np.testing.assert_allclose(gram[m,:80,80],z[:,m].T@right/32,atol=1.e-13)
        np.testing.assert_allclose(rotated[m,:80,80],z[:,m].T@np.roll(right,1)/32,atol=1.e-13)
        error=estimates[:,:,m]-y[:,m]
        np.testing.assert_allclose(directions[m],error@error.T/32,atol=1.e-13)


def test_invalid_input():
    q,estimates,p,v,y=fake()
    for changed in [p[:,:63],p*np.nan,p*.8]:
        with pytest.raises(ValueError):
            model.features(q,estimates,changed,v)
    with pytest.raises(ValueError):
        runner.moments(q,estimates,p,v,y[:-1])


def test_replay_withheld_networks():
    torch.set_num_threads(1)
    rng=np.random.default_rng(42)
    torch.manual_seed(138)
    ordinal=[runner.ordinal.Ordinal().double().eval() for _ in range(2)]
    threshold=[runner.Extended().double().eval() for _ in range(2)]
    x=torch.as_tensor(rng.integers(0,200,(3,128,5)),dtype=torch.double)
    y=torch.as_tensor(rng.integers(0,200,(3,96,6)),dtype=torch.double)
    held=np.asarray([0,2])
    dist,state=runner.validation(ordinal,threshold,x,y,held)
    assert dist.shape==(len(held),32,6,16) and state.shape==(len(held),32,64)
    ref,_=runner.schedule.estimate(ordinal,threshold,x,y,held)
    actual=[runner.build(np.repeat(a[None],6,axis=0),np.repeat(b[None],6,axis=0))[0][3]
            for a,b in zip(dist,state,strict=True)]
    np.testing.assert_allclose(ref,actual,atol=2.e-12,rtol=0.)


def test_folds_do_not_use_held_counts():
    rng=np.random.default_rng(37)
    x=torch.as_tensor(rng.integers(0,100,(12,128,5)),dtype=torch.double)
    y=torch.as_tensor(rng.integers(0,100,(12,128,6)),dtype=torch.double)
    for perm in runner.partitions(12)[:4]:
        _,s=runner.fold_inputs(x,y,perm)
        changed=y.clone()
        changed[torch.arange(12)[:,None],perm[:,96:]]=float('nan')
        np.testing.assert_array_equal(s,runner.fold_inputs(x,changed,perm)[1])
    with pytest.raises(ValueError):
        runner.fold_inputs(x,y,torch.zeros_like(perm))
