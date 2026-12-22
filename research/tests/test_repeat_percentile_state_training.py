import numpy as np
import torch

from scripts.repeat_pattern_target import thresholds, codes
from scripts.repeat_percentile_state_training import StateModel, cutoffs, states, train
from scripts.repeat_sparse_distill import new_model, sparse
from scripts.repeat_surface_network import GRID


def inputs():
    torch.manual_seed(95)
    return torch.randint(0, 40, (3, 128, 13)).float(), torch.rand(3, 15, 7)


def test_cutpoints_and_classes_match_saved_count_interface_with_ties():
    ref, _ = inputs()
    ref[0, :, 7] = 0
    ref[1, :, 8] = 1024
    index = cutoffs(ref)
    labels = states(ref[:, :, 7:], index)
    for i, example in enumerate(ref[:, :, 7:]):
        y = example.numpy().astype(int)
        cut = thresholds(y)
        np.testing.assert_array_equal(GRID[index[i].numpy()], cut[:2])
        np.testing.assert_array_equal(labels[i].numpy(), codes(y, cut)%4)


def test_initial_prediction_is_independent_and_queries_are_separate():
    ref, query = inputs()
    base = new_model()
    model = StateModel(base)
    index = cutoffs(ref)
    with torch.no_grad():
        prob = model(ref, query, index, explicit=True).softmax(-1)
        plain = model(ref, query, index, explicit=False).softmax(-1)
        torch.testing.assert_close(prob, plain, rtol=0., atol=0.)
        direct = sparse(base, ref, query)
        a, b = [torch.stack([1.-direct[i, :, j, k] for i,k in enumerate(index[:, j])])
                for j in (0, 1)]
        expected = torch.stack([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b], -1)
        torch.testing.assert_close(prob, expected, rtol=0., atol=2.1e-5)
        model.project.weight.normal_()
        model.adjust.weight.normal_(std=.01)
        adjusted = model(ref, query, index, explicit=True)
        other = model(ref, query[:, :7], index, explicit=True)
        torch.testing.assert_close(adjusted[:, :7], other, atol=1e-4, rtol=1e-4)
        assert not torch.equal(adjusted, model(ref, query, index, explicit=False))


def test_gradient_enters_reference_projection_only_when_enabled():
    ref, query = inputs()
    for explicit in [False, True]:
        model = StateModel(new_model())
        model(ref, query, cutoffs(ref), explicit=explicit).log_softmax(-1)[:, :, 0].mean().backward()
        assert bool(torch.count_nonzero(model.project.weight.grad)) == explicit
        assert torch.isfinite(model.adjust.weight.grad).all()


def test_tiny_paired_fit_preserves_parent_and_masked_projection():
    x = np.random.default_rng(42).integers(1, 25, size=(6, 256, 6))
    base = new_model()
    old = base.project.weight.detach().clone()
    fits = train(base, x, x, np.array([.5, .5]), np.tile([0, 1], 3), 91, steps=2)
    torch.testing.assert_close(old, base.project.weight)
    assert not torch.count_nonzero(fits['masked']['project.weight'])
    assert torch.count_nonzero(fits['explicit']['project.weight'])
