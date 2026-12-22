from copy import deepcopy
import numpy as np
import pytest
import torch

from scripts.repeat_five_rank import RankNet
from scripts.repeat_five_shared import Shared, predict
from scripts.repeat_five_context import Context, sample, train


def model_and_panels(randomize=True):
    torch.manual_seed(31)
    prior = Shared(RankNet())
    model = Context(deepcopy(prior))
    if randomize:
        torch.nn.init.normal_(model.change[-1].weight, std=.03)
    panels = [torch.randint(30, (n, 5)).double() for n in (141, 146, 142)]
    measured = torch.randint(25, (3,128,6)).double()
    return prior.double(), model.double(), panels, measured


def test_exact_initial_ragged_solution_and_original_weights():
    prior, model, panels, y = model_and_panels(False)
    expected = predict(prior, panels, y)
    for left,right in zip(expected,model.issue(panels,y),strict=True):
        torch.testing.assert_close(left,right,atol=2e-12,rtol=0.)


def test_disabling_the_contribution_and_summary_only_permutation():
    prior, model, panels, y = model_and_panels()
    shuffled = torch.arange(127,-1,-1).repeat(3,1)
    baseline = predict(prior, panels, y)
    disabled = model.issue(panels, y, mode='disabled', permutation=shuffled)
    original = model.issue(panels, y)
    changed = model.issue(panels, y, permutation=shuffled)
    for a,b,c,d in zip(baseline,disabled,original,changed,strict=True):
        torch.testing.assert_close(a,b,rtol=0.,atol=2e-12)
        assert abs(c-d).max() > 1e-5
    with pytest.raises(ValueError):
        model.issue(panels,y,mode='bad')


def test_batched_predictions_and_gradients_match_separate_issue():
    _, model, panels, y = model_and_panels()
    x = torch.stack([p[:141] for p in panels])
    first, _ = model(x,y)
    second = torch.stack(model.issue(list(x),y))
    torch.testing.assert_close(first,second,rtol=0.,atol=2e-12)
    loss = first.square().mean()
    loss.backward()
    for part in (model.summary,model.change,model.network.shared,model.network.base.map):
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in part.parameters())
        assert sum(w.grad.abs().sum() for w in part.parameters()) > 0.


def test_ragged_row_and_person_invariance():
    _, model, panels, y = model_and_panels()
    permuted = [torch.cat((x[:128].flip(0),x[128:].flip(0))) for x in panels[::-1]]
    for mode in ('full','local_mean','lab_local','no_shared','no_local'):
        normal = model.issue(panels, y, mode=mode)
        reverse = model.issue(permuted, y.flip((0,1)), mode=mode)
        for a,b in zip(normal,reverse[::-1],strict=True):
            torch.testing.assert_close(a,b.flip(0),rtol=0.,atol=4e-12)


def source():
    site = np.repeat(['A','B'], 8)
    owners = np.r_[np.arange(16),np.repeat(np.arange(16),np.arange(16)%4)]
    mass = np.full(16, 1/16)
    return site,owners,mass


def test_sample_specimens_before_blocks():
    torch.manual_seed(5)
    site,owners,mass = source()
    seen = []
    for _ in range(120):
        draw = sample(site,mass,owners)
        assert len(set(owners[draw])) == 8
        assert len(set(site[owners[draw]])) == 1
        seen.extend(draw.tolist())
    assert set(seen)==set(range(len(owners)))


def test_matched_sampling_matches_augmentation_and_single_thread_updates():
    site,owners,mass = source()
    rng = np.random.default_rng(42)
    x = rng.integers(30, size=(len(owners),256,5))
    y = rng.integers(25, size=(len(owners),256,6))
    net = Shared(RankNet())
    traces = []
    for model in (deepcopy(net),Context(deepcopy(net))):
        trace = []
        params = train(model,x,y,site,mass,owners,37301,steps=6,average_every=1,trace=trace)
        assert all(torch.isfinite(v).all() for v in params.values())
        assert len(trace)==6
        traces.append(trace)
    assert traces[0]==traces[1]
