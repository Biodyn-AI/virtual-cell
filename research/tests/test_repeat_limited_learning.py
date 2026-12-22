import numpy as np
import pytest
import torch

from scripts import repeat_limited_learning as learn
from scripts.repeat_sparse_distill import new_model, sparse
from scripts.repeat_pooled_learning import adapted


def test_relative_head_matches_previous_model_for_same_input():
    torch.manual_seed(7)
    parent = new_model()
    direct = learn.Limited(parent,anchored=False)
    ref = torch.randint(0,20,(2,16,13)).float()
    q = torch.randint(0,20,(2,31,7)).float()
    expected = sparse(adapted(parent),ref,q)
    torch.testing.assert_close(direct(ref,q),expected,rtol=0,atol=0)


def test_anchor_only_sees_seven_measured_channels_and_uses_same_person():
    torch.manual_seed(2)
    ref = torch.randint(0,20,(2,16,13)).float()
    query = torch.randint(0,20,(2,91,7)).float()
    original = learn.anchor(ref,query)
    ref[:,:,7:] += 1000
    torch.testing.assert_close(learn.anchor(ref,query),original)
    query[0] += 100
    after = learn.anchor(ref,query)
    torch.testing.assert_close(original[1],after[1])
    assert after[0]>original[0]


@pytest.mark.parametrize('bad',[15,17,128])
def test_prevent_accidental_access_to_extra_references(bad):
    model = learn.Limited(new_model(),anchored=True)
    with pytest.raises(ValueError):
        model(torch.ones(1,bad,13),torch.ones(1,768,7))


def test_absent_positive_examples_and_large_counts_keep_anchor_valid():
    model = learn.Limited(new_model(),anchored=True)
    ref = torch.zeros(1,16,13)
    query = torch.tensor([[[0.]*7,[13000.]*7]])
    cdf = model(ref,query)
    assert cdf.shape==(1,2,6,64)
    assert (cdf.min()>=0 and cdf.max()<=1 and cdf.diff(dim=-1).min()>=-1.e-6)
    cdf.mean().backward()
    assert model.absolute.weight.grad.abs().sum()>0
    assert model.gate.weight.grad.abs().sum()>0


def test_training_reproducibility_and_shared_initial_state():
    net = new_model()
    panels = {'P1_X':np.random.default_rng(42).integers(0,40,(260,27))}
    runs = [learn.train(panels,net,'stable',2,1) for i in range(2)]
    for branch in ('relative','anchored'):
        for name,value in runs[0][branch].items():
            torch.testing.assert_close(value,runs[1][branch][name])
    assert not torch.equal(runs[0]['anchored']['base.output.1.weight'],net.output[1].weight)
