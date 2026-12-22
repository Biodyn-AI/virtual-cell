import numpy as np
import pytest

from scripts import repeat_limited_evaluate as evaluate
from scripts.repeat_surface_score import loss_table


def test_partitions_are_disjoint_and_unchanged_queries():
    sample = dict(x=np.arange(128*7).reshape(128,7),
                  y=np.arange(128*6).reshape(128,6),query=np.zeros((768,7),int))
    parts = list(evaluate.splits(sample))
    assert len(parts)==8
    for j,(ref,query) in enumerate(parts):
        assert tuple(ref.shape)==(1,16,13)
        np.testing.assert_array_equal(ref.numpy()[0],np.c_[sample['x'],sample['y']][j*16:(j+1)*16])
        np.testing.assert_array_equal(query.numpy()[0],sample['query'])
    sample['y'] = sample['y'][:-1]
    with pytest.raises(ValueError):
        list(evaluate.splits(sample))


def test_independent_reference_errors_are_not_ensemble_errors():
    rng = np.random.default_rng(16)
    y = rng.integers(30,size=(12,6))
    cdf = rng.random((8,3,12,6,64))
    values = np.sort(cdf,axis=-1)
    names = ['left','right','limited']
    methods,scores,variation = evaluate.aggregate(names,iter(values),y)
    assert methods==['left','right','left+right','25:left+right','75:left+right','limited']
    combined = np.stack([values[:,0],values[:,1],values[:,:2].mean(1),
                         .25*values[:,0]+.75*values[:,1],.75*values[:,0]+.25*values[:,1],
                         values[:,-1]],axis=1)
    expected = np.mean([loss_table(block,y)[:6] for block in combined],axis=0)
    np.testing.assert_allclose(scores,expected,rtol=1.e-10)
    np.testing.assert_allclose(variation,expected[[0,1,-1]]-loss_table(values.mean(0),y)[:3])
    assert np.all(variation>0)
    with pytest.raises(ValueError):
        evaluate.aggregate(names,iter(values[:7]),y)


def test_larger_budgets_excluded_from_rival_set():
    rng = np.random.default_rng(77)
    names = ['observed','anchored','relative','limited']
    scores = rng.random((8,4))*.01+.5
    larger = rng.random((8,2))*.01+.1
    report = evaluate.summarize(names,scores,larger,draws=128)
    assert report['primary']['competitors']==3
    assert report['primary']['winner'] in names[:3]
    assert report['more_data']['sparse128']['percent']<0
    assert report['more_data']['observed128']['percent']<0
