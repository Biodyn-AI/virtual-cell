"""1128. Assay transfer invariants, independent of validation measurements."""
import numpy as np
import pytest
import torch

from scripts import protein1128 as model


def test_decoder_uses_only_visible_and_paired_with_equivariant_ranks():
    torch.manual_seed(42)
    net = model.Attention(model.net.Recover())
    observations = torch.poisson(torch.full((2, 67, 11), 3.))
    z = model.net.features(observations[:, :, :5], model.net.VISIBLE)
    ref = observations[:, :32, 5:]
    hidden = model.net.HIDDEN
    before = net(z, ref, hidden)[0]
    assert before.shape == (2, 35, 6)
    torch.testing.assert_close(before.mean(1), torch.full((2, 6), .5))
    order = torch.randperm(35)
    reordered = torch.cat([z[:, :32].flip(1), z[:, 32:][:, order]], 1)
    after = net(reordered, ref.flip(1), hidden)[0]
    torch.testing.assert_close(before[:, order], after, atol=1e-5, rtol=1e-5)
    before.square().mean().backward()
    assert net.keys.weight.grad.abs().sum() > 0
    assert not torch.allclose(before, net(z, torch.zeros_like(ref), hidden)[0])


def test_assay_noise_reproducible_nonnegative_and_original_unchanged():
    cells = np.full((2, 112, 11), 12, dtype=np.float32)
    noisy = model.perturb(np.random.default_rng(42), cells)
    assert np.min(noisy) >= 0 and not np.array_equal(cells, noisy)
    np.testing.assert_array_equal(noisy, model.perturb(np.random.default_rng(42), cells))
    assert np.all(cells == 12)


def test_refuse_new_unapproved_source(monkeypatch):
    monkeypatch.setattr(model.base.old.bank.source, 'site_map', lambda: {'other': {}})
    with pytest.raises(ValueError, match='Unexpected'):
        model.sources()


def test_mixed_losses_match_naive():
    from scripts.protein1128_issue import compare
    rng = np.random.default_rng(16)
    counts = rng.integers(0, 3, (20, 6))
    arrays = rng.uniform(size=(3, len(counts), 6))
    labels, losses = compare(dict(zip(['one', 'two', 'candidate'], arrays)), counts, 2)
    truth = model.base.percentile(counts)
    trials = [arrays[0], arrays[1]]
    trials.extend((k * arrays[0] + (10 - k) * arrays[1]) / 10 for k in range(1, 10))
    trials.append(arrays[2])
    np.testing.assert_allclose(losses, ((np.stack(trials) - truth)**2).mean(1), atol=1e-14)
    assert len(labels) == 12 and labels[-1] == 'candidate'


def test_forecast_does_not_mix_programs():
    from scripts.protein1128_issue import batches
    audit = {'A1': {'draws': 1}, 'B1': {'draws': 2}, 'B2': {'draws': 1}}
    assert list(batches(audit, ['A', 'B'])) == [
        ('A', 0, ['A1']), ('B', 0, ['B1', 'B2']), ('B', 1, ['B1'])]
