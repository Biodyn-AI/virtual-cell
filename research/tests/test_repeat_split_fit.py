import numpy as np
import pytest

from scripts import repeat_split_fit as study
from scripts.repeat_split_experts import EXPERTS
from scripts.repeat_surface_score import loss_table


def test_leave_lab_out_uses_no_held_labels():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(6, 6, 4))
    z[:, :, 0] = 1.
    error = rng.normal(size=(6, 2, 6, len(EXPERTS), 3))
    grams = error @ error.swapaxes(-1, -2)
    sites = np.array(['a', 'b', 'c', 'a', 'a', 'b'])
    fit = study.train(z, grams, sites, omit='a')
    grams[sites == 'a'] *= 1e4
    second = study.train(z, grams, sites, omit='a')
    assert fit == second
    with pytest.raises(ValueError):
        study.train(z, grams, sites, omit='unknown')


def test_pair_scores_are_exact_and_exclude_split_nominee():
    rng = np.random.default_rng(5)
    y = rng.integers(10, size=(5, 6))
    cdf = np.sort(rng.random((15, 5, 6, 64)), axis=-1)
    names, losses = study.expanded(cdf, y)
    assert len(set(names)) == len(names) == len(losses) == 288
    assert names[-1] == 'split' and not any('split+' in k and 'fixed_split+' not in k for k in names)
    index = names.index('25:stable_joint+shared')
    blend = .25 * cdf[0] + .75 * cdf[-2]
    expected = loss_table(np.stack([blend, cdf[-1]]), y)
    np.testing.assert_allclose(losses[[index, -1]], expected[:2])
