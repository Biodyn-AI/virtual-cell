import numpy as np
import pytest
import torch

from scripts.repeat_viability_completion import summaries, inputs, learn, predict, relatives


def sample():
    # The first two records are duplicate acquisitions. The third shares a plate.
    x = np.full((8, 2, 3), 100.)
    return dict(mono=x, grid=100. + np.arange(8)[:,None,None]*np.ones((8,3,3)),
                site=np.array(list('AAAAAAAB')), pair=np.array(list('pppppqrp')),
                line=np.array(list('aabcdaeZ')), plate=np.array(['a','b','a','c','d','e','','']))


def test_training_context_never_sees_self_duplicates_or_its_plate():
    support = sample()
    query = {k:v[:1] for k,v in support.items() if k != 'grid'}
    info = summaries(support,query)
    assert info.shape == (1,3,3,12)
    np.testing.assert_allclose(info[0,0,0], [3.5,.5,np.log(3),1]*2+[5.,0,np.log(2),1])
    other = relatives(support,query)
    np.testing.assert_array_equal(other[0],np.full((1,3,3),3.5))
    np.testing.assert_array_equal(other[1],np.full((1,3,3),5.))
    support['grid'][[0,1,2,6,7]] = -1.e6
    np.testing.assert_array_equal(summaries(support,query),info)
    np.testing.assert_array_equal(relatives(support,query),other)


def test_same_drugs_other_lines_weighted_by_actual_visible_similarity():
    support = sample()
    support['mono'][4] -= 15
    query = {k:v[:1] for k,v in support.items() if k != 'grid'}
    info = summaries(support,query)[0,0,0]
    ratio = np.exp(-1.)
    assert info[4] == pytest.approx((3 + ratio*(104-85*.85))/(1+ratio))
    assert info[6] == pytest.approx(np.log1p((1+ratio)**2/(1+ratio**2)))
    assert info[-1] == 1.


def test_empty_groups_and_removing_sources_preserve_the_starting_value():
    support = sample()
    info = summaries(support,support)
    assert not np.any(info[-1])
    start, both = inputs(support,info,'full')
    assert both.shape == (2,8,3,3,28)
    assert float(start[0,0,0]) == pytest.approx(1.+(.5*3.5*2/5+.25*5/4)/100)
    for mode in ('no_context','no_start'):
        value, x = inputs(support,info,mode)
        np.testing.assert_allclose(value,1.)
        assert bool(torch.any(x[...,16:])) == (mode=='no_start')
    with pytest.raises(ValueError):
        inputs(support,info,'bad')


def test_training_and_prediction_have_exchange_and_duplicate_invariance():
    support = sample()
    rng = np.random.default_rng(42)
    support['mono'] -= rng.uniform(0,20,size=(8,2,3))
    support['grid'] -= rng.uniform(0,20,size=(8,3,3))
    query = {k:v[:3] for k,v in support.items() if k != 'grid'}
    states = learn(support,'full',steps=3,seeds=(4,))
    forward = predict(states,support,query,'full')
    reverse = dict(support,mono=support['mono'][:,::-1],grid=support['grid'].transpose(0,2,1))
    other = predict(states,reverse,dict(query,mono=query['mono'][:,::-1]),'full')
    np.testing.assert_allclose(forward,other.transpose(0,2,1),rtol=0.,atol=2e-5)
    np.testing.assert_array_equal(predict(states,support,query,'full'),forward)
    assert forward.shape == (3,3,3)
