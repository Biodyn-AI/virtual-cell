import numpy as np
import pytest

from scripts.repeat_percentile_isolation import components, interaction_design, project_indices


def test_removing_nested_inputs_leaves_the_fixed_midpoint_and_public_controls():
    base = np.arange(84)[:, None, None] * np.ones((84, 11, 6))/100
    public = np.full((6, 11, 6), .91)
    clean = components(base, public)
    assert clean.shape == (40, 11, 6)
    np.testing.assert_array_equal(clean[:34], base[np.r_[37:48, 51:53, 58:68, 69:78, 81, 82]])
    np.testing.assert_array_equal(clean[34:], public)
    assert len(project_indices('all')) == 79
    np.testing.assert_array_equal(project_indices('all'), np.r_[0:53, 58:84])


def test_excluded_predictions_cannot_change_any_interaction():
    rng = np.random.default_rng(42)
    base = rng.random((84, 24, 6))
    public = rng.random((6, 24, 6))
    corrupted = base.copy()
    corrupted[53:58] = np.nan
    np.testing.assert_array_equal(components(base, public), components(corrupted, public))
    clean = interaction_design(base)
    assert clean.shape == (144, 170)
    np.testing.assert_array_equal(clean, interaction_design(corrupted))
    np.testing.assert_array_equal(clean[:, :34], components(base, public)[:34].reshape(34, -1).T)


def test_refuse_missing_or_reordered_inputs():
    base = np.zeros((84, 7, 6))
    with pytest.raises(ValueError):
        components(base, base[:5])
    with pytest.raises(ValueError):
        components(base[:-1], base[:6])
    with pytest.raises(ValueError):
        project_indices('nested')
    base[52] = np.nan
    with pytest.raises(ValueError):
        components(base, base[:6])
