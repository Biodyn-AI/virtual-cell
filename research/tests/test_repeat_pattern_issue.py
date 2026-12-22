import numpy as np
import pytest
import torch

from scripts import repeat_pattern_issue as issue


def test_roster_counts_roundtrip_and_cutoff_leakage(tmp_path):
    roster = issue.methods(['matched', 'balanced', 'channel', 'pooled', 'kumo', 'local'])
    assert len(set(roster)) == len(roster) == 42 and roster[-1] == 'pattern'
    n = len(issue.INITIAL)
    assert n == 30
    rng = np.random.default_rng(82)
    x = rng.integers(30, size=(128, 7))
    y = rng.integers(60, size=(128, 6))
    query = rng.integers(30, size=(768, 7))
    sample = dict(x=x, y=y, query=query, ids=np.arange(768), reference_ids=np.arange(768, 896))
    cut = issue.target.thresholds(y)
    probs = np.ones((n, 768, 64)) / 64
    path = tmp_path / 'case.npz'
    issue.save(path, sample, cut, probs, 'a'*64)
    stored = issue.read(path, sample, 'a'*64)
    np.testing.assert_array_equal(stored, probs)
    with pytest.raises(ValueError):
        issue.read(path, dict(sample, y=np.zeros_like(y)), 'a'*64)
    with pytest.raises(ValueError):
        issue.read(path, sample, 'b'*64)
    with pytest.raises(ValueError):
        issue.read(path, dict(sample, ids=sample['ids'][::-1]), 'a'*64)


def test_control_turns_off_dependence():
    rng = np.random.default_rng(4)
    torch.manual_seed(4)
    teachers = [issue.model.channel.network().eval()]
    models = [issue.model.Pattern().eval() for _ in range(2)]
    ref = torch.randint(0, 60, (1, 128, 13)).float()
    q = torch.randint(0, 60, (1, 32, 7)).float()
    cut = issue.target.thresholds(ref[0, :, 7:].numpy().astype(int))
    forecasts = issue.predict(models, teachers, ref, q, cut)
    assert list(forecasts) == issue.INITIAL[-5:]
    for law in forecasts.values():
        np.testing.assert_allclose(law.sum(1), 1., atol=1e-6)
    np.testing.assert_allclose(forecasts['recombined'] @ issue.target.BITS,
                               forecasts['pattern'] @ issue.target.BITS, atol=1e-6)
    np.testing.assert_allclose(forecasts['recombined'], forecasts['pattern'], atol=1e-6)
