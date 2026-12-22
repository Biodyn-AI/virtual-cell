import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth import logistic_step, delay_factor, dose_groups


def test_logistic_and_delayed_action_recover_exact_simulation():
    cap = 240.0
    t = np.array([24.0, 48.0, 72.0])
    n = cap / (1 + 3 * np.exp(-t / 28))
    np.testing.assert_allclose(
        logistic_step(n[:1], n[1:2], np.array([cap])), np.log2(n[2] / n[1]), atol=1e-12
    )
    tau = 25.0
    int_effect = lambda a, b: (b - a) - tau * (np.exp(-a / tau) - np.exp(-b / tau))
    assert np.isclose(delay_factor(tau), int_effect(48, 72) / int_effect(24, 48))
    assert delay_factor(0) == 1


def test_group_forecasts_require_no_late_measurements_and_average_in_count_units():
    fields = dict(
        site=np.array(["Lab"] * 3),
        plate=np.array(["p"] * 3),
        line=np.array(["A"] * 3),
        drug=np.array(["X"] * 3),
        dose=np.ones(3),
    )
    early = np.array([[3.0, 5.0], [5.0, 7.0], [np.nan, 8.0]])
    frame = dose_groups(fields, early, None)
    assert len(frame) == 1
    assert (
        frame["count24"][0] == 4
        and frame["count48"][0] == 6
        and np.isnan(frame["count72"][0])
    )
    frame = dose_groups(fields, early, np.array([8.0, 10.0, 15.0]))
    assert frame["count72"][0] == 9 and frame["replicates"][0] == 2


def test_density_estimate_uses_observed_dose_series_only():
    from repeat_sparse_growth import features, capacity_from_doses

    doses = np.array([0.0, 0.1, 1.0, 10.0, 100.0])
    names = np.array(["Lab"] * 5)
    meta = dict(site=names, plate=names, line=names, drug=names, dose=doses)
    early = np.array([[30.0, 52.0], [30, 50], [30, 48], [30, 46], [30, 44]])
    a = dose_groups(meta, early, None)
    b = dose_groups(meta, early, np.arange(5.0) + 1)
    xa, da = capacity_from_doses(a, features(a))
    xb, db = capacity_from_doses(b, features(b))
    np.testing.assert_equal(xa, xb)
    assert da == db and da["Lab"]["curves"] == 1 and (xa > 1).all()
