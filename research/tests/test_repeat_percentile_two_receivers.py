import numpy as np
import pytest

from scripts.repeat_percentile_two_receivers import fit, paired_minimum, PUBLIC, NAMES


def test_identical_forecast_coefficients_exclude_both_receivers():
    rng = np.random.default_rng(42)
    history = {}
    for site in range(6):
        x = rng.random((6, 90, 77))
        history[site] = x.transpose(0, 2, 1) @ x / 90
    models = fit(history, (1, 3))
    assert len(models) == 19 and list(models)[-1] == 'frozen'
    assert len(PUBLIC) == 22 and len(set(NAMES)) == 77
    history[1][:] = history[3][:] = np.nan
    masked = fit(history, (3, 1))
    for name, w in models.items():
        np.testing.assert_array_equal(w, masked[name])
        np.testing.assert_allclose(w.sum(1), 1., atol=1e-10)
    shared = models['frozen']
    assert shared.shape == (6, 77) and not shared[:, 70:].any()
    assert not models['replace'][:, 61:63].any()
    np.testing.assert_array_equal(shared, np.repeat(shared[:1], 6, axis=0))
    with pytest.raises(ValueError):
        fit(history, (1, 1))


def test_penalty_and_marker_order_match_direct_constrained_solve():
    rng = np.random.default_rng(17)
    grams = {i: np.stack([np.diag(rng.random(77)) for _ in range(6)]) for i in range(6)}
    bank = fit(grams, (4, 5))
    g = np.mean([grams[i] for i in range(4)], axis=0)
    w = 1./(np.diagonal(g, axis1=1, axis2=2)+1e-6)
    np.testing.assert_allclose(bank['all_marker'], w/w.sum(1, keepdims=True))
    for key in ('cal_20_shared_1e-06', 'cal_22_marker_1e-04'):
        assert not bank[key][:, [i for i, v in enumerate(NAMES) if v not in PUBLIC]].any()


def test_reselection_is_exact_for_ties_and_reversals():
    rng = np.random.default_rng(23)
    loss = rng.random((9, 112))
    loss[:, 5] = loss[:, 0]
    loss[:, 50:] += 1.
    counts = rng.multinomial(9, np.full(9, 1/9), size=200)
    np.testing.assert_allclose(paired_minimum(loss, counts), (counts @ loss).min(1)/9)
    np.testing.assert_array_equal(paired_minimum(np.ones_like(loss), counts), np.ones(200))
