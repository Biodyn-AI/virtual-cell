"""Small synthetic pilots with independently countable offsets and cuts."""
import numpy as np
import pytest
import torch
from scripts.repeat_live_pooling import (Panel, classes, clocks, quota, strata, log_prior, standardize,
                   network, blend, tree, components, NAMES)


def test_native_lags_and_clocks():
    np.testing.assert_array_equal(classes(np.arange(-1,9),'Clemson20'),[5,0,1,1,2,2,3,3,4,4])
    np.testing.assert_array_equal(classes(np.arange(-1,5),'Granada'),[5,0,1,2,3,4])
    with pytest.raises(ValueError):
        classes(np.array([1,5]),'Granada')
    clocks('history',np.array([2,46]),np.array([48,70]))
    with pytest.raises(ValueError):
        clocks('history',np.array([2,46.5]),np.array([48,70]))
    with pytest.raises(ValueError):
        clocks('clock',np.array([2,70]),np.array([48,70]))


def test_birth_prior_uses_pilot_only():
    cell=strata(np.array([2,4,4,32,55]),np.array([0,0,1,1,1]))
    np.testing.assert_array_equal(cell,[0,1,10,17,17])
    y=np.array([0,1,1,5])
    base=np.array([2,3,1,1,1,2])/10.
    p=np.exp(log_prior(y,cell))
    np.testing.assert_allclose(p[17],(256*base+np.eye(6)[5])/257,rtol=3e-7)
    np.testing.assert_allclose(p[2],base,rtol=3e-7)
    np.testing.assert_allclose(p.sum(1),1.,atol=2e-7)
    np.testing.assert_array_equal(log_prior(y,cell),log_prior(y,cell[:-1]))


def test_scaling_ignores_queries_and_blend_has_known_limit():
    x=np.array([[0,1],[2,1],[1,1],[100,1]],dtype=np.float32)
    standardize(x,2)
    np.testing.assert_array_equal(x,[[-1,0],[1,0],[0,0],[5,0]])
    np.testing.assert_allclose(blend(np.array([.7]),np.array([.3]),64,.1),[.525])
    assert quota([100,100])==[512,512]
    assert quota([1,1000000000])==[1,1023]
    assert quota([200])==[1024]


def synthetic(site):
    rng=np.random.default_rng(42)
    x=rng.normal(size=(90,60)).astype('f')
    x[:,-1]=site=='Granada'
    return Panel(site,x,np.arange(90)%18,np.arange(80)%6,np.linspace(.1,.6,10),14,.33,
        np.arange(10),np.ones(10),np.full(10,48))


def test_deterministic_forecasts_restrict_each_query():
    torch.set_num_threads(1)
    panels=[synthetic(k) for k in ('Clemson20','Granada')]
    base=network(panels,'shared',seed=337,steps=4)
    panels[1].x[-1,:-1]+=12.
    changed=network(panels,'shared',seed=337,steps=4)
    np.testing.assert_array_equal(base[0],changed[0])
    np.testing.assert_array_equal(base[1][:-1],changed[1][:-1])
    assert base[1][-1]!=changed[1][-1]
    recent=network(panels,'recent',seed=337,steps=4)
    for s in panels:
        s.x[:,-34:-1]=0.
    paired=network(panels,'shared',seed=337,steps=4)
    np.testing.assert_array_equal(recent,paired)
    assert np.asarray(tree(panels)).shape==(2,10)
    outputs=components(panels,steps=4,seeds=(337,))
    assert len(NAMES)==len(set(NAMES))==12
    assert len(outputs)==2
    for m in outputs:
        assert m.shape==(10,12) and np.all((0<=m)&(m<=1))
    with pytest.raises(ValueError):
        components([panels[0],synthetic('Clemson10')],steps=4,seeds=(337,))
