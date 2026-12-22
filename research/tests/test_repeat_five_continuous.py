import numpy as np
import pytest
import torch

from scripts.repeat_five_categorical import Conditional, classify
from scripts.repeat_five_continuous import Extended, continuous, shuffle_sides
from scripts.repeat_pattern_target import BITS


def measured():
    gen = torch.Generator().manual_seed(7)
    x = torch.randint(0,20,(3,136,5),generator=gen).double()
    y = torch.randint(0,21,(3,128,6),generator=gen).double()
    y[0,:,1] = 0
    return x,y


def test_within_side_terms_have_zero_mean_and_match_pairwise_definition():
    _,y = measured()
    cut,code = classify(y,y)
    s = 1.-2.*BITS[code.numpy()]
    raw = y.numpy()
    mid = ((raw[:,None]<raw[:,:,None]).mean(2)+(raw[:,None]<=raw[:,:,None]).mean(2))/2
    t = (s==1).mean(1,keepdims=True)+(s<0)-2.*mid
    features = continuous(y).numpy()
    np.testing.assert_array_equal(features[:,:,:6],t)
    np.testing.assert_array_equal(features.mean(1),0.)
    for sign in (-1,1):
        np.testing.assert_array_equal((t*(s==sign)).sum(1),0.)
    pair = np.stack([t[:,:,i]*s[:,:,j]+t[:,:,j]*s[:,:,i] for i in range(6) for j in range(i+1,6)],2)
    np.testing.assert_array_equal(features[:,:,6:],pair-pair.mean(1,keepdims=True))
    assert cut[0,1]==0 and not features[0,:,1].any()


def test_side_shuffle_preserves_cutoffs_and_codes_not_continuous_features():
    _,y = measured()
    permuted = shuffle_sides(y,451)
    assert not torch.equal(continuous(y),continuous(permuted))
    assert torch.equal(shuffle_sides(y,451),permuted)
    assert torch.equal(y.sort(1).values,permuted.sort(1).values)
    a,b = classify(y,y)
    c,d = classify(permuted,permuted)
    assert torch.equal(a,c) and torch.equal(b,d)


def test_extension_starts_exactly_at_the_original_pair_network():
    x,y = measured()
    torch.manual_seed(42701)
    old = Conditional().double()
    torch.manual_seed(42701)
    new = Extended().double()
    assert torch.equal(new(x,y,2),old(x,y,2))
    assert not new.effect.any()
    new(x,y,2).square().mean().backward()
    assert torch.isfinite(new.effect.grad).all() and new.effect.grad.norm()>0


def test_controls_and_no_higher_order_interaction():
    x,y = measured()
    net = Extended().double()
    with torch.no_grad():
        net.effect.copy_(torch.eye(21,dtype=torch.double))
    r = {}
    for mode in ('off','single','pairs','all'):
        net.mode = mode
        r[mode] = net.design(x,y,2)[4]
    torch.testing.assert_close(r['all']-r['off'],r['single']+r['pairs']-2*r['off'])
    assert not r['all'][:,:,net.order>2].any()
    assert not torch.equal(r['all'],r['single'])
    logits = net(x,y,2)
    delta = logits@net.basis[:,net.order>2]/64.
    torch.testing.assert_close(delta,torch.zeros_like(delta),rtol=0,atol=1.e-12)


def test_invalid_mode_counts_and_order():
    x,y = measured()
    net = Extended().double()
    with pytest.raises(ValueError):
        continuous(y[:,:127])
    with pytest.raises(ValueError):
        continuous(-y)
    with pytest.raises(ValueError):
        net(x,y,6)
    net.mode = 'invalid'
    with pytest.raises(ValueError):
        net(x,y,2)


def test_model_equivariant_to_reordering_paired_examples():
    x,y = measured()
    net = Extended().double()
    with torch.no_grad():
        net.effect.normal_(std=.03)
    reorder = torch.randperm(128)
    same = torch.cat([x[:,reorder],x[:,128:]],1)
    torch.testing.assert_close(net(x,y,2),net(same,y[:,reorder],2),atol=1.e-12,rtol=0)
