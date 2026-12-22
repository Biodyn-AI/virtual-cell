import numpy as np
import pytest
import torch

from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared
from scripts.repeat_five_context import Context
from scripts.repeat_five_rotations import fold, rank32, METHODS, verify, rotate


def example():
    torch.manual_seed(1)
    rng = np.random.default_rng(128)
    x = rng.integers(30,size=(3,128,5))
    y = rng.integers(10,size=(3,128,6))
    models = []
    for _ in range(2):
        base = RankNet()
        context = Context(Shared(RankNet()))
        torch.nn.init.normal_(context.change[-1].weight, std=.05)
        models.append(tuple(m.double().eval() for m in
                            (RankNet(False),base,Shared(base),Shared(RankNet()),
                             Shared(RankNet()),context)))
    return x,y,models


def test_all_held_labels_are_excluded_for_every_recipient():
    x,y,models = example()
    original = fold(models,x,y,2)
    y[:,64:96] = 100
    changed = fold(models,x,y,2)
    assert original.shape==(3,6,32,6) and len(METHODS)==6
    np.testing.assert_array_equal(original,changed)
    y[:,:64] = 100
    fresh = fold(models,x,y,2)
    np.testing.assert_array_equal(original[:,0],fresh[:,0])
    for key in range(1,6):
        assert np.max(abs(fresh[:,key]-original[:,key]))>1e-5


def test_person_cell_permutation_and_ragged_agreement():
    x,y,models = example()
    original = fold(models,x,y,0)
    alternate = fold(models,x,y,0,separate=True)
    np.testing.assert_allclose(original,alternate,rtol=0.,atol=2e-12)
    reverse = np.r_[np.arange(31,-1,-1),np.arange(127,31,-1)]
    other = fold(models,x[::-1][:,reverse],y[::-1][:,reverse],0)
    np.testing.assert_allclose(original,other[::-1,:,::-1],rtol=0.,atol=2e-12)


def test_integrity_of_all_four_rotations_and_empirical_ranks():
    x,y,models = example()
    y[:,:32,3] = 0
    forecasts,targets = rotate(models,x,y)
    assert forecasts.shape==(3,6,128,6)
    np.testing.assert_array_equal(targets[:,:32,3],.5)
    np.testing.assert_array_equal(rank32(y[:,64:96]),targets[:,64:96])
    losses = verify(forecasts,targets,y)
    expected = ((forecasts-targets[:,None])**2).mean((0,2))
    np.testing.assert_allclose(losses,expected,rtol=0.,atol=2e-14)
    targets[1,35,0] = 0.
    with pytest.raises(ValueError):
        verify(forecasts,targets,y)


def test_unexpected_inputs_rejected():
    x,y,models = example()
    with pytest.raises(ValueError):
        fold(models,x,y,4)
    with pytest.raises(ValueError):
        fold(models,np.tile(x,(1,2,1)),y,1)
    with pytest.raises(ValueError):
        fold(models,x,y[:,:96],1)
