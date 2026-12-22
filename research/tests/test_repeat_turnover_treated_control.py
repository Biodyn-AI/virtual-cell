import numpy as np
import pytest
from repeat_turnover_treated_control import extract, fit_rate


def test_held_values_are_refused_and_reference_is_protein_matched():
    z = {
        "ids": np.array(["A", "B", "C"]),
        "anchor": np.array([True, False, True]),
        "early": np.array([[0.9, 0.8], [0.8, 0.7], [0.6, 0.7]]),
        "late_cal": np.array([[0.4, 0.6], [np.nan, np.nan], [0.3, 0.5]]),
    }
    layout = extract(z, z)
    assert layout["ids"].tolist() == ["A", "C"]
    np.testing.assert_equal(layout["control24"], [0.5, 0.4])
    np.testing.assert_equal(layout["treated24"], [0.5, 0.4])
    with pytest.raises(ValueError):
        extract(z, z | {"late_cal": np.nan_to_num(z["late_cal"])})


def test_rate_can_recover_exact_scaled_condition_change():
    q = np.linspace(0.3, 0.7, 35)
    change = np.linspace(-0.02, 0.04, 35)
    y = q * np.exp(4 * change)
    observed, _ = fit_rate(q, change, y, np.arange(35) < 21)
    np.testing.assert_allclose(observed, y, atol=1e-10)


def test_held_treated_outcomes_cannot_influence_any_fold_forecast(monkeypatch):
    import repeat_turnover_treated_control as study
    from sklearn.dummy import DummyRegressor

    monkeypatch.setattr(study, "ExtraTreesRegressor", lambda **kwargs: DummyRegressor())
    monkeypatch.setattr(
        study, "HistGradientBoostingRegressor", lambda **kwargs: DummyRegressor()
    )
    rng = np.random.default_rng(42)
    n = 40
    control6 = rng.uniform(0.5, 0.95, (n, 3))
    treated6 = rng.uniform(0.5, 0.95, (n, 3))
    u = rng.uniform(0.2, 0.8, (n, 3))
    y = rng.uniform(0.2, 0.8, n)
    train = np.arange(n) < 25
    values = {
        "control6": control6,
        "treated6": treated6,
        "physical_control24": u,
        "control24": np.median(u, 1),
        "treated24": y,
    }
    first, _ = study.forecast(values, train)
    changed = y.copy()
    changed[~train] = 1 - y[~train]
    second, _ = study.forecast(values | {"treated24": changed}, train)
    assert first.keys() == second.keys()
    for key in first:
        np.testing.assert_equal(first[key], second[key])
