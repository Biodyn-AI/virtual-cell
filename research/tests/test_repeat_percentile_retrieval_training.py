import numpy as np
import torch

from scripts.repeat_percentile_context_size import paired
from scripts.repeat_percentile_retrieval_training import RetrievalModel, adapt, split
from scripts.repeat_sparse_distill import new_model, sparse


def test_retrieval_rows_follow_the_original_96_and_32_cell_episodes():
    x = torch.arange(5*128).reshape(5, 128, 1).expand(-1, -1, 6).float()
    aux = x[:, :, :1].expand(-1, -1, 36)
    torch.manual_seed(500031)
    _, original, visible, measured = paired(x, 2*x, 8)
    torch.manual_seed(500031)
    ref, query, target, extra = split(x, 2*x, aux)
    for expected, actual in [(original, ref), (visible, query), (measured, target)]:
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
    assert extra.shape == (8, 128, 36)
    torch.testing.assert_close(extra[:, :, 0], torch.cat([ref[:, :, 0], query[:, :, 0]], 1))


def test_zero_initialization_restores_original_and_queries_do_not_share_outcomes():
    base = new_model().eval()
    model = RetrievalModel(base).eval()
    ref = torch.randint(0, 60, (2, 128, 13)).float()
    q = torch.randint(0, 60, (2, 9, 7)).float()
    aux = torch.randn(2, 137, 18)
    with torch.no_grad():
        raw = sparse(base, ref, q)
        torch.testing.assert_close(model(ref, q, aux), raw, atol=0., rtol=0.)
        model.extra.weight.normal_(std=.01)
        changed = model(ref, q, aux)
        aux[:, -1] = 0.
        alone = model(ref, q, aux)
        torch.testing.assert_close(alone[:, :-1], changed[:, :-1], rtol=0., atol=0.)
        assert not torch.equal(changed[:, -1], alone[:, -1])
        torch.testing.assert_close(model(ref, q, torch.zeros_like(aux)), raw, atol=0., rtol=0.)


def test_same_features_produce_identical_updates_and_preserve_the_parent():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 60, (4, 128, 6))
    extra = rng.normal(size=(4, 128, 18))
    base = new_model()
    original = base.project.weight.detach().clone()
    fits = adapt(base, x, x, np.concatenate([extra, extra], 2), 500057, steps=2)
    torch.testing.assert_close(base.project.weight, original)
    assert fits['matched']['extra.weight'].abs().max() > 0
    for name in fits['matched']:
        torch.testing.assert_close(fits['matched'][name], fits['shuffled'][name], atol=0., rtol=0.)
