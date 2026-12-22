import numpy as np
import pytest

from scripts.paper_measurement import isotope_diagnostics, paired, pilot_masks


def test_pilot_never_uses_held_fold_or_later_times():
    group = np.repeat(np.arange(3), 9)
    clock = np.tile(np.arange(3, 12), 3)
    for count in (1, 2, 4):
        for fold in range(3):
            train, test = pilot_masks(group, clock, fold, count)
            assert train.sum() == 2 * count and test.sum() == 5
            assert np.all(group[train] != fold) and np.all(group[test] == fold)
            assert clock[train].max() < clock[test].min()
    with pytest.raises(ValueError):
        pilot_masks(group, clock, 0, 5)


def test_paired_uses_ratio_of_means_and_preserves_groups():
    a, b = np.array([4.0, 1.0, 1.0]), np.array([1.0, 1.5, 1.0])
    summary = paired(a, b)
    assert summary["gain_pct"] == pytest.approx(100 * (1 - b.sum() / a.sum()))
    assert summary["omit_gain_pct"][0] == pytest.approx(-25)
    assert paired([0, 0], [1, 2])["gain_pct"] is None
    with pytest.raises(ValueError):
        paired(a, [1, 2])
    with pytest.raises(ValueError):
        paired(a, [1, np.nan, 2])


def test_mass_and_shape_are_separable_diagnostics():
    y = np.array([[0.5, 0.25, 0.25], [0.5, 0.25, 0.25]])
    pred = np.array([[0.8, 0.10, 0.10], [0.5, 0.5, 0.0]])
    loss = isotope_diagnostics(pred, y, y)
    np.testing.assert_allclose(loss["total_floor"], [0.30, 0.0])
    np.testing.assert_allclose(loss["excess"], [0.0, 0.25], atol=1e-14)
    np.testing.assert_allclose(loss["mass_adjusted"], [0.0, 0.25], atol=1e-14)
    np.testing.assert_allclose(loss["shape_free"], [0.0, 0.50], atol=1e-14)
    with pytest.raises(ValueError):
        isotope_diagnostics(pred, pred, y)
    with pytest.raises(ValueError):
        isotope_diagnostics(pred * 0.5, y, y)


def test_development_blocks_weight_equally_and_undefined_shape_is_reported():
    from scripts.paper_measurement import study_means

    assert study_means([{"a": 2}, {"a": 4}]) == {"a": 3.0}
    empty = np.array([[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="Undefined conditional shape"):
        isotope_diagnostics(empty, empty, empty)


def test_terminal_pilot_window_precedes_queries():
    group = np.repeat(np.arange(3), 9)
    clock = np.tile(np.arange(3, 12), 3)
    train, query = pilot_masks(group, clock, 0, 2, start=5)
    assert clock[train].tolist() == [5, 6, 5, 6]
    assert min(clock[query]) == 7
    with pytest.raises(ValueError):
        pilot_masks(group, clock, 0, 2, start=6)
