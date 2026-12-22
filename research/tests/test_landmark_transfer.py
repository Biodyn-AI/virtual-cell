import numpy as np
import pytest

from vhcell.landmark_transfer import LandmarkTransfer, fit_landmark_transfer, group_folds


def example():
    rng = np.random.default_rng(59)
    pilots = rng.normal(size=(64, 4))
    outcomes = np.column_stack((2 * pilots[:, 0] - pilots[:, 2], np.ones(64), -pilots[:, 3]))
    return pilots, outcomes, np.repeat(np.arange(32), 2)


def test_group_folds_are_exclusive_and_order_invariant():
    groups = np.array(['b', 'a', 'c', 'd', 'a', 'e', 'e'])
    ids = group_folds(groups)
    assert len(set(ids)) == 4
    np.testing.assert_array_equal(group_folds(groups[::-1])[::-1], ids)
    assert all(len(set(ids[groups == g])) == 1 for g in groups)


def test_predicts_unseen_linear_outcomes_with_coherent_weights(tmp_path):
    pilots, outcomes, groups = example()
    model = fit_landmark_transfer(pilots[:48], outcomes[:48], groups[:48])
    expected = model.predict(pilots[48:])
    assert np.abs(expected - outcomes[48:]).mean() < 0.13
    np.testing.assert_allclose(model.weights.sum(axis=0), 1)
    assert (model.weights >= 0).all()
    np.testing.assert_allclose(expected[:, 1], 1, atol=1e-12)
    model.save(tmp_path / 'trained.npz')
    restored = LandmarkTransfer.load(tmp_path / 'trained.npz')
    np.testing.assert_array_equal(restored.predict(pilots[48:]), expected)


def test_sparse_outcomes_and_missing_pilots_use_only_historical_values():
    pilots, outcomes, groups = example()
    pilots[::4, 0] = np.nan
    pilots[:, 1] = np.nan
    outcomes[::4, 2] = np.nan
    outcomes[:, 1] = np.nan
    outcomes[0, 1] = 7
    model = fit_landmark_transfer(pilots[:48], outcomes[:48], groups[:48])
    one = model.predict(pilots[48:49])
    np.testing.assert_allclose(one, model.predict(pilots[48:])[:1], atol=1e-12)
    assert np.isfinite(model.predict(np.full((2, 4), np.nan))).all()
    np.testing.assert_allclose(one[0, 1], 7)
    with pytest.raises(ValueError):
        model.predict(pilots[:, :2])


def test_rejects_unidentifiable_targets_or_groups():
    pilots, outcomes, groups = example()
    with pytest.raises(ValueError):
        fit_landmark_transfer(pilots, outcomes, np.zeros(len(groups)))
    outcomes[:, 2] = np.nan
    with pytest.raises(ValueError):
        fit_landmark_transfer(pilots, outcomes, groups)
