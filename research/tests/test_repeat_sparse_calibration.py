"""Cross-fit only the paired reference and preserve the score's probability geometry."""
import numpy as np
import pytest
import torch

from scripts.repeat_sparse_calibration import columns, crossfit, correct, fit, grams, risk
from scripts.repeat_surface_network import GRID
from scripts.repeat_surface_score import WIDTHS


class Trace:
    def __call__(self,ref,q):
        # The first common marker is at original position 0. Identities encode folds.
        assert ref.shape==(8,112,27) and q.shape==(8,16,20)
        assert not ref[:,:,1].count_nonzero() and not q[:,:,1].count_nonzero()
        for paired,held in zip(ref,q):
            assert not set(paired[:,0].tolist()).intersection(held[:,0].tolist())
        return (q[:,:,:1,None]/128).expand(8,16,7,64)


def test_reference_predictions_align_with_held_rows():
    ref = torch.ones(1,128,13)
    ref[0,:,0] = torch.arange(128)
    cdf,errors = crossfit([Trace()],ref)
    np.testing.assert_array_equal(cdf[:,0,5],np.arange(128)/128)
    np.testing.assert_array_equal(errors+cdf,np.tile((GRID[:-1]>=1),(128,6,1)))


def example():
    rng = np.random.default_rng(42)
    shape = (12,6,64)
    small,observed,distilled = [np.sort(rng.random(shape),axis=-1) for _ in range(3)]
    student = (observed+distilled)/2
    field = dict(small_mean=small,observed=observed,distilled=distilled,
                 stable_mean=observed,spectrum_mean=distilled,student=student,
                 direct=small,auxiliary=small,starting=.75*student+.25*small)
    arrays = dict(x=rng.poisson(12,(128,7)),query=rng.poisson(10,(12,7)),y=rng.poisson(3,(128,6)))
    cdf = np.sort(rng.random((128,6,64)),axis=-1)
    errors = (arrays['y'][...,None]<=GRID[:-1])-cdf
    base,terms = columns(field,arrays,cdf,errors)
    return base,terms,rng.poisson(8,(12,6))


def test_weighted_geometry_and_probability_constraints():
    base,terms,y = example()
    names = list(terms)
    gram = grams(base,terms,y)
    assert gram.shape==(6,len(names)+1,len(names)+1)
    weights = fit(names,{'source':[gram]})
    before = risk(gram,names,{k:[0]*6 for k in names})
    after = risk(gram,names,weights)
    truth = y[...,None]<=GRID[:-1]
    direct = base+sum(terms[k]*np.array(w)[None,:,None] for k,w in weights.items())
    np.testing.assert_allclose(after,((direct-truth)**2@WIDTHS).mean())
    assert after<before
    estimate = correct(base,terms,weights)
    assert estimate.min()>=0 and estimate.max()<=1 and np.diff(estimate).min()>=0
    assert ((estimate-truth)**2@WIDTHS).mean()<=after+1.e-6
    with pytest.raises(ValueError):
        correct(base,terms,{})
    with pytest.raises(ValueError):
        fit(names,{})


def test_averaging_gives_each_acquisition_equal_weight():
    base,terms,y = example()
    first,second = grams(base,terms,y),grams(base,terms,y+10)
    names = list(terms)
    a = fit(names,{'a':[first],'b':[second,second,second]})
    b = fit(names,{'a':[first,second]})
    for key in names:
        np.testing.assert_allclose(a[key],b[key],atol=1.e-10)
