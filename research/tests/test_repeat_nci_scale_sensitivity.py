import numpy as np

from scripts.repeat_nci_binary_net_loss import physical_risk_features
from scripts.repeat_nci_scale_sensitivity import risk_features, training_folds


def test_scale_endpoints_reproduce_original_physical_features():
    names = ["shrunk_blend", "previous_growth", "constant_viability", "within_cell_growth",
             "between_cell_growth", "own_weight_growth", "days_since_previous"]
    rng = np.random.default_rng(42)
    curves = rng.normal(3, 5, size=(31, 3, 7))
    curves[:, :, 5] = .4
    curves[:, :, 6] = 14
    flat = curves.reshape(len(curves), -1)
    columns = [f"d{i}/{name}" for i in range(3) for name in names]
    for fraction, mode in [(0, "fixed_scale"), (1, "full")]:
        expected = physical_risk_features(curves, names, mode)
        np.testing.assert_allclose(risk_features(flat, columns, fraction), expected, atol=1e-12)


def test_date_folds_share_no_preparations_and_score_each_later_quarter_once():
    dates = np.array([f"2020-01-{i:02}" for i in range(1, 13)] * 4)
    sites = np.repeat(["FF", "FG"], len(dates) // 2)
    folds = list(training_folds(sites, dates))
    assert len(folds) == 2
    for train, validate in folds:
        for site in np.unique(sites):
            assert max(dates[train & (sites == site)]) < min(dates[validate & (sites == site)])
        assert not np.any(train & validate)
    assert not np.any(folds[0][1] & folds[1][1])
    assert np.count_nonzero(folds[0][1] | folds[1][1]) == len(dates) // 2
