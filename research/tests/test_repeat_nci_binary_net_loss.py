import numpy as np
import pytest

from scripts.repeat_nci_binary_net_loss import physical_risk_features, brier_endpoints
from scripts.repeat_nci_brier_ceiling import common_truth_ceiling


def test_dose_at_predicted_minimum_sets_spread_and_prior_is_clipped():
    fields = {
        "shrunk_blend": [12., -10., 4.], "previous_growth": [-500., -5., 30.],
        "constant_viability": [0., 1., -30.], "within_cell_growth": [1., 3., 90.],
        "between_cell_growth": [8., 10., 80.], "own_weight_growth": [1., .6, 0.],
        "unshrunk_rate": [-500., 2., 40.], "days_since_previous": [8., 8., 8.],
    }
    x = np.array(list(fields.values())).T[None, :, :]
    full = physical_risk_features(x, list(fields))
    np.testing.assert_allclose(full[0], [2., 25., 6., 14. / 5., np.log(5), np.log(9)])
    fixed = physical_risk_features(x, list(fields), "fixed_scale")
    assert fixed[0, 0] == pytest.approx(10 / 15)
    own = physical_risk_features(x, list(fields), "own")
    assert own[0, 0] == 25
    with pytest.raises(ValueError):
        physical_risk_features(x[:, :2], list(fields))


def test_binary_gain_bounds_are_exact_for_both_possible_assay_classes():
    nominee = np.array([.3, .7, .5])
    rival = np.array([.8, .2, .5])
    low, high = brier_endpoints(nominee, rival)
    zero = rival**2 - nominee**2
    one = (1 - rival)**2 - (1 - nominee)**2
    np.testing.assert_allclose(low, np.minimum(zero, one))
    np.testing.assert_allclose(high, np.maximum(zero, one))
    np.testing.assert_allclose(high - low, 2 * abs(rival - nominee))
    with pytest.raises(ValueError):
        brier_endpoints([.2], [1.01])


def test_common_event_certificate_bounds_every_binary_outcome_with_opposite_rivals():
    from itertools import product
    p = np.array([.5, .5, .2, .8])
    q = np.column_stack([p + .15, p - .15])
    cells = np.array(["A", "A", "B", "C"])
    certificate = common_truth_ceiling(p, q, cells, .1)
    weights = np.array([1/6, 1/6, 1/3, 1/3])
    radius = np.array(certificate["radii"])
    attainable = []
    for truth in product((0, 1), repeat=4):
        y = np.array(truth, dtype=float)
        paired = (q-y[:,None])**2 - (p-y)[:,None]**2
        attainable.append(np.min(weights @ paired - radius))
    assert certificate["dual_upper"] >= max(attainable) - 1e-12
    assert certificate["binary_witness_lower"] <= max(attainable) + 1e-12
    assert certificate["dual_upper"] < min(certificate["separate_rival_upper"]) - .02
    assert sum(certificate["dual_rival_weights"]) == pytest.approx(1)
