"""The transfer study does not modify any original source or gating procedure."""
from itertools import permutations

import numpy as np
import pytest
import torch

from scripts import repeat_five_transfer_gate as study
from scripts import repeat_five_crossfit as crossfit
from scripts import repeat_five_gating as gating
from scripts.repeat_five_smooth import split
from scripts.repeat_surface_score import GRID


def test_nested_masks_and_orientation():
    rng = np.random.default_rng(42)
    x = rng.integers(10, size=(3, 128, 5))
    y = rng.integers(10, size=(3, 128, 6))
    partition = split(3)
    for h, j in permutations(range(4), 2):
        visible, paired = study.reduced(x, y, partition, h, j)
        assert visible.shape == (3, 96, 5) and paired.shape == (3, 64, 6)
        broken = y.astype(float)
        for i in range(3):
            missing = np.r_[partition[h, i], partition[j, i]]
            broken[i, missing] = np.nan
            np.testing.assert_array_equal(paired[i], np.delete(y[i], missing, 0))
            np.testing.assert_array_equal(visible[i, :64], np.delete(x[i], missing, 0))
            np.testing.assert_array_equal(visible[i, 64:], x[i, partition[j, i]])
        damaged = x.astype(float)
        damaged[np.arange(3)[:, None], partition[h]] = np.nan
        for a,b in zip(study.reduced(damaged, broken, partition, h, j),
                       (visible, paired), strict=True):
            assert torch.equal(a,b)
    with pytest.raises(ValueError):
        study.reduced(x, y, partition, 1, 1)
    with pytest.raises(ValueError):
        study.reduced(x, y, partition*0, 0, 1)


def test_same_unmodified_networks_at_96_and_verified_64():
    torch.set_num_threads(1)
    torch.manual_seed(542)
    nets = [model().double().eval() for model in
            (crossfit.ordinal.Cumulative,)*2 + (crossfit.retrieval.Retrieval,)*2]
    rng = np.random.default_rng(9)
    x = rng.integers(4, size=(2, 128, 5))
    y = rng.integers(8, size=(2, 128, 6))
    y[:, :, 0] = 0
    y[:, :, 1] = 4096
    order = split(2)
    a, b = crossfit.hold(x, y, order[0])
    reference = crossfit.estimate(nets, a, b, True)
    direct, gap = study.adapter(nets, a, b)
    np.testing.assert_allclose(direct, np.stack(reference[:2], 1), atol=1e-10, rtol=0.)
    assert gap < 1e-9
    x64, y64 = study.reduced(x, y, order, 0, 1)
    inner, gap = study.adapter(nets, x64, y64)
    assert gap < 1e-9 and inner.shape == (2, 2, 32, 6, 64)
    assert gating.valid(inner)
    np.testing.assert_allclose(inner[:, :, :, 0, 0], np.ones((2,2,32)), atol=.2)
    with pytest.raises(ValueError):
        study.adapter(nets, a, b[:, :63])


def test_nested_weights_match_original_on_repeated_blocks():
    rng = np.random.default_rng(540)
    counts = rng.integers(10, size=(2, 32, 6))
    p = np.sort(rng.random((2, 4, 32, 6, 64)), axis=-1)
    def repeat(k):
        return np.tile(p, (1, 1, k, 1, 1)), np.tile(counts, (1, k, 1))
    original, _ = gating.fit(*repeat(4))
    nested, gap = study.fit(*repeat(3))
    assert gap < 1e-9
    for name in original:
        np.testing.assert_allclose(original[name], nested[name], atol=2e-8, rtol=0.)
    held = study.predict(p, nested)
    assert held.shape == (2, 8, 32, 6, 64)
    for i, curves in enumerate(p):
        compare = gating.issue(curves, original)
        np.testing.assert_allclose(held[i, :6], compare[3:9], atol=1e-8)
        np.testing.assert_allclose(held[i, -1], compare[9], atol=1e-8)
    with pytest.raises(ValueError):
        study.fit(*repeat(4))


def test_family_minimum_direct_and_ties():
    rng = np.random.default_rng(5)
    y = rng.integers(20, size=(96,6))
    p = np.sort(rng.random((96, 6, 4, 64)), axis=-1)
    p[:, 0] = p[:, 0, :1]
    weight = study.family(p,y)
    assert weight[0] == pytest.approx(.5)
    assert np.min(weight)>=0 and np.max(weight)<=1
    for k in range(6):
        base, local = p[:,k,:2].mean(1), p[:,k,2:].mean(1)
        target = y[:,k,None]<=GRID[:-1]
        scale = max(1e-6, ((base-local)**2 @ gating.WIDTH).mean()/4)
        def risk(w):
            z = w*base+(1-w)*local
            return ((z-target)**2 @ gating.WIDTH).mean()+.5*scale*(w-.5)**2
        assert risk(weight[k]) <= min(risk(w) for w in np.linspace(0,1,51))+1e-13
