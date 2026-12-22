"""Synthetic checks of the count thinning rule and paired learning experiment."""
import math

import numpy as np
import pytest
import torch

from scripts import repeat_six_learning as six
from scripts.repeat_pattern_target import BITS


def test_probabilities_are_exact_binomial_tails_including_boundaries():
    y = torch.tensor([[[7., 2., 3., 9., 7., 20.], [8., 7., 1., 0., 8., 5.]]])
    rate = torch.tensor([[[.5, 1., .25, 0., .9, .125]]])
    cut = torch.tensor([[2., 1., 3., 4., 7., 6.]])
    joint = six.conditional(y, rate, cut).numpy()[0]
    for i, row in enumerate(y.int()[0]):
        probs = []
        for n, r, k in zip(row.tolist(), rate[0, 0].tolist(), cut.int()[0].tolist()):
            probs.append(sum(math.comb(n, x) * r**x * (1-r)**(n-x) for x in range(k+1, n+1)))
        expected = np.where(BITS, probs, 1.-np.array(probs)).prod(1)
        np.testing.assert_allclose(joint[i], expected, atol=1e-7, rtol=0.)
    assert np.allclose(joint.sum(-1), 1.)


def test_one_query_cannot_change_training_inputs_or_reference_cutoffs():
    source = torch.arange(2*256*13, dtype=torch.float32).reshape(2, 256, 13) % 40
    changed = source.clone()
    changed[0, 128, 7:] = 9999
    changed[:, :, 4] = 12345
    torch.manual_seed(15)
    a = six.example(source)
    torch.manual_seed(15)
    b = six.example(changed)
    for x, y in zip(a[:3], b[:3]):
        assert torch.equal(x, y)
    assert a[0][:, :, 4].count_nonzero() == a[1][:, :, 4].count_nonzero() == 0
    assert a[3].keys() == {'sampled', 'integrated'}
    for target in a[3].values():
        assert target.shape == (2, 128, 64)
        torch.testing.assert_close(target.sum(-1), torch.ones(2, 128))
    assert a[3]['sampled'].unique().tolist() == [0., 1.]
    assert torch.equal(a[3]['integrated'][:, 1:], b[3]['integrated'][:, 1:])


def test_conditional_loss_has_same_gradient_as_expected_random_loss():
    torch.manual_seed(84)
    logits = torch.randn(1, 1, 64, requires_grad=True)
    probability = torch.rand(1, 1, 64).softmax(-1)
    direct = six.loss(logits, probability)
    expected = sum(w * six.loss(logits, y[None, None]) for w, y in zip(probability[0, 0], torch.eye(64)))
    torch.testing.assert_close(torch.autograd.grad(direct, logits)[0], torch.autograd.grad(expected, logits)[0])


def test_noninteger_counts_rejected():
    with pytest.raises(ValueError):
        six.conditional(torch.full((1, 3, 6), .25), torch.ones(1, 1, 6), torch.zeros(1, 6))
