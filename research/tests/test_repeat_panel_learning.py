import numpy as np
import pytest
import torch

from scripts.repeat_panel_learning import draw, groups, perturb, thin


def test_source_exclusion_and_balanced_laboratory_probabilities():
    panels = {'P1_X': 1, 'P3_Y': 2, 'FredHutch-S1': 3, 'Novartis-S2': 4,
              'Oxford-a': 5, 'Oxford-b': 6, 'Cambridge-y': 7}
    names, weights = groups(panels, 'Oxford')
    assert set(names) == set(panels) - {'Oxford-a', 'Oxford-b'}
    np.testing.assert_allclose([dict(zip(names, weights))[k] for k in ('P1_X','P3_Y','Cambridge-y')],
                               [.125, .125, .25])
    with pytest.raises(ValueError):
        groups({**panels, 'NIH-a': 8}, 'none')
    with pytest.raises(ValueError):
        groups(panels, 'Xvir')


def test_disjoint_references_and_queries_come_from_same_panel():
    torch.manual_seed(31)
    cells = torch.arange(900, dtype=torch.float).reshape(-1, 1)
    sizes = torch.tensor([500, 400])
    batch = draw(cells, sizes, torch.tensor([.5, .5]), 64)
    assert batch.shape == (64, 256, 1)
    for episode in batch:
        assert len(torch.unique(episode)) == 256
        assert torch.all(episode < 500) or torch.all(episode >= 500)


def test_noise_preserves_nonnegative_counts_and_includes_real_panels():
    torch.manual_seed(31)
    x = torch.randint(0, 300, (32, 256, 27)).float()
    for mode in ('background', 'contrast', 'thinning'):
        values = perturb(x, mode)
        assert values.shape == x.shape and values.min() >= 0
        assert torch.isfinite(values).all() and torch.equal(values, values.round())
        keep = (values == x).flatten(1).all(1)
        assert keep.any() and not keep.all()


def test_thinning_without_ambient_signal_preserves_zeros_and_never_adds_tags():
    torch.manual_seed(19)
    x = torch.randint(0, 40, (16, 256, 27)).float()
    x[0] = 0
    y = thin(x, background=False)
    assert torch.all((y >= 0) & (y <= x)) and torch.equal(y, y.round())
    assert y[0].sum() == 0 and y.sum() < x.sum()
