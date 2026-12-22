import numpy as np
import pytest
import torch

from scripts.repeat_surface_depth import historical_panels, episode, remeasure


def test_training_uses_only_allowed_studies_and_ny_donors(tmp_path):
    pair = np.tile(np.arange(1024)[:, None], (1, 27))
    np.savez(tmp_path/'development.npz', P1_0=pair, P7_0=pair+3000)
    np.savez(tmp_path/'historical.npz', **{'Novartis-a': pair+6000, 'FredHutch-b': pair+9000})
    training = historical_panels(tmp_path, 'FredHutch')
    assert set(training) == {'P1_0', 'Novartis-a'}
    assert set(historical_panels(tmp_path, 'Novartis')) == {'P1_0', 'FredHutch-b'}
    assert len(historical_panels(tmp_path, 'none')) == 3
    np.savez(tmp_path/'historical.npz', **{'Cambridge-a': pair})
    with pytest.raises(ValueError):
        historical_panels(tmp_path, 'none')


def test_episode_never_reuses_a_row_across_query_and_calibration():
    rows = torch.arange(900, dtype=torch.float32)[:, None].expand(-1, 27)
    sampled = episode(rows, torch.tensor([0, 400]), torch.tensor([400, 500]), 100)
    assert sampled.shape == (100, 256, 27)
    for panel in sampled:
        ids = panel[:, 0]
        assert len(torch.unique(ids)) == 256
        assert torch.all(ids < 400) or torch.all(ids >= 400)


def test_augmented_counts_are_finite_integers_and_weighted_toward_real_measurements():
    torch.manual_seed(456)
    counter = torch.arange(27).float().expand(80, 256, 27).clone()
    draws = remeasure(counter)
    assert draws.shape == counter.shape and (draws >= 0).all() and torch.isfinite(draws).all()
    assert torch.equal(draws, draws.round())
    unchanged = torch.all(draws == counter, dim=(1, 2))
    assert 4 <= unchanged.sum() <= 38
