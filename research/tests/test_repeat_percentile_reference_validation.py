import numpy as np
import pytest

from scripts.repeat_percentile_reference_validation import coefficients, held_rows, partition


def test_participants_excluded_before_model_fit():
    groups = [partition(17, i) for i in range(4)]
    assert sorted(np.concatenate([test for _, test in groups])) == list(range(17))
    for j, (train, test) in enumerate(groups):
        assert test.tolist() == list(range(j, 17, 4))
        assert not set(train).intersection(test) and len(train)+len(test)==17
    with pytest.raises(ValueError):
        partition(2, 0)


def test_all_cells_forecast_only_from_other_rows():
    context, test = held_rows()
    assert context.shape == (4, 96) and test.shape == (4, 32)
    assert test.ravel().tolist() == list(range(128))
    for a, b in zip(context, test, strict=True):
        assert sorted(np.r_[a,b]) == list(range(128))


def test_shared_and_marker_projections_with_tie_and_boundary_cases():
    old = np.full((2,128,6), .4)
    new = old + np.array([.1,.1,.1,.1,0.,.2])
    truth = old + np.array([-.2,.1,.02,.2,.3,.1])
    shared, markers = coefficients(old, new, truth)
    assert np.isclose(shared, .032/.08)
    np.testing.assert_allclose(markers, [0.,1.,.2,1.,0.,.5])
    shared, markers = coefficients(old, old, truth)
    assert shared == 0 and not np.any(markers)
    with pytest.raises(ValueError):
        coefficients(old, new, truth*np.nan)
