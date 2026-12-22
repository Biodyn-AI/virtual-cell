"""Small synthetic contracts for the pooled-protein sensitivity audit."""
from itertools import combinations
import numpy as np
import pytest

from scripts.repeat_surface_sensitivity_replay import (
    GRID, NOMINEE, method_order, pooled, verify_fits,
)


def test_all_4278_losses_match_literal_equal_probability_blends():
    grid = np.array([0,2,5,20,60])
    y = np.array([[0,1],[2,5],[60,500]])
    rng = np.random.default_rng(42)
    f = np.sort(rng.random((93,3,2,4)),axis=-1).astype('float32')
    names = [f'm{i}' for i in range(64)]+[NOMINEE]
    extra = [f'extra{i}' for i in range(28)]
    methods = method_order(names,extra)
    assert len(set(methods))==4279
    assert methods[:92]==names[:-1]+extra
    assert methods[92]=='m0+m1' and methods[-2:] == ['extra26+extra27',NOMINEE]
    raw = list(f.astype(float))
    explicit = raw[:-1]+[(a+b)/2 for a,b in combinations(raw[:-1],2)]+raw[-1:]
    truth = y[...,None]<=grid[:-1]
    expected = [(((v-truth)**2) @ np.diff(np.log1p(grid))).mean() for v in explicit]
    np.testing.assert_allclose(pooled(f,y,grid),expected,rtol=0,atol=1e-13)


def test_reserved_nominee_cannot_be_replaced_or_repeated():
    names = [f'm{i}' for i in range(64)]+[NOMINEE]
    extra = [f'extra{i}' for i in range(28)]
    with pytest.raises(ValueError):
        method_order(names,extra[:-1]+[NOMINEE])
    with pytest.raises(ValueError):
        method_order(names[::-1],extra)


def test_weight_replay_rejects_replaced_extra_prediction():
    x = np.arange(12).reshape(4,3)
    shape = (4,7,len(GRID)-1)
    methods = ['kumo','multi','marginal']
    raw = np.stack([np.full(shape,.6),np.full(shape,.2),np.full(shape,.7)]).astype('float32')
    expected = np.stack([raw[0],raw[1]])
    weights = {'first':{'kumo':1.},'second':{'kumo':-1.}}
    verify_fits(methods,raw,x,weights,expected)
    with pytest.raises(AssertionError):
        verify_fits(methods,raw,x,weights,expected[::-1])
