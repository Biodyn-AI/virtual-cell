from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multitask_carbon import profile_distance, project_profiles, carbon_transitions, grouped_losses


def test_project_leaves_three_separate_physical_distributions():
    raw = np.tile(np.arange(17), (4, 1))
    projected = project_profiles(raw)
    for block in (projected[:, :7], projected[:, 7:12], projected[:, 12:]):
        assert np.all(block >= 0)
        np.testing.assert_allclose(block.sum(axis=1), 1)
    np.testing.assert_allclose(profile_distance(projected, projected), 0)


def test_transition_preserves_identical_early_late_data():
    rng = np.random.default_rng(42)
    early = np.hstack([rng.dirichlet(np.ones(n), 17) for n in (7, 5, 5)])
    np.testing.assert_allclose(carbon_transitions(early, early, early[3:8], 1), early[3:8], atol=1e-12)


def test_each_donor_contributes_once():
    groups, values = grouped_losses(np.array([1, 1, 2]), np.array([[1., 3.], [3., 1.], [8., 7.]]))
    assert list(groups) == [1, 2]
    np.testing.assert_array_equal(values, [[2, 2], [8, 7]])
