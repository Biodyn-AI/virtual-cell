import numpy as np

from scripts.repeat_citrate_blending import adjust


def test_fold_calibration_ignores_every_held_outcome_and_duplicate_fragments():
    rng = np.random.default_rng(1281)
    x = rng.random((12, 4))
    y = rng.dirichlet(np.ones(6), size=12)
    anchor = rng.dirichlet(np.ones(6), size=(12, 2))
    donors = np.repeat(np.arange(6), 2)
    held = donors == 0
    expected, weights = adjust(x, y, anchor, donors, held)
    assert np.all((weights >= 0) & (weights <= 1))
    y[held] = np.nan
    duplicate = np.r_[np.arange(12), 2, 3]
    corrected, _ = adjust(x[duplicate], y[duplicate], anchor[duplicate],
                          donors[duplicate], held[duplicate])
    np.testing.assert_allclose(corrected, expected)


def test_exact_mechanistic_profile_is_preserved_including_held_fragments():
    rng = np.random.default_rng(2)
    x = rng.random((6, 3))
    y = rng.dirichlet(np.ones(6), size=6)
    truth = y[:, None, :]
    held = np.arange(6) < 2
    corrected, weights = adjust(x, y, truth, np.arange(6), held)
    np.testing.assert_allclose(weights, 1)
    np.testing.assert_allclose(corrected, truth[held])


def test_closed_form_matches_explicit_joint_penalized_least_squares():
    rng = np.random.default_rng(108)
    x = rng.normal(size=(18, 3))
    profiles = rng.dirichlet(np.ones(6), size=18)
    y = .4 * profiles + .6 * rng.dirichlet(np.ones(6), size=18)
    held = np.arange(18) >= 16
    predicted, weights = adjust(x, y, profiles[:, None, :], np.arange(18), held)
    assert 0 < weights[0] < 1
    z = (x - x[~held].mean(axis=0)) / x[~held].std(axis=0)
    # Six separate linear regressions share one coefficient on the precursor.
    design = np.kron(np.column_stack([np.ones(len(z)), z]), np.eye(6))
    design = np.column_stack([design, profiles.ravel()])
    penalty = np.diag(np.r_[np.zeros(6), np.full(18, np.sqrt(2 * 16)), 0.])
    direct = np.linalg.lstsq(np.vstack([design[:96], penalty]),
                             np.r_[y[~held].ravel(), np.zeros(25)], rcond=None)[0]
    np.testing.assert_allclose(weights[0], direct[-1])
    np.testing.assert_allclose(predicted[:, 0], (design[96:] @ direct).reshape(2, 6))
