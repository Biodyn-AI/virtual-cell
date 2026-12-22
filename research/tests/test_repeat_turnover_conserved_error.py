import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_conserved_error import signed_error, folded_errors


def test_a_calibration_or_held_id_cannot_have_been_in_its_predictor_fit():
    forecast = dict(
        ids=np.array(["A", "B"]),
        anchors=np.array(["A"]),
        names=np.array(["tabicl/residual/median"]),
        values=np.array([[0.2], [0.4]]),
    )
    with pytest.raises(ValueError, match="inside its own fit"):
        signed_error(forecast, {"A": 0.1, "B": 0.1})


def test_each_local_calibrator_prediction_is_independent_of_its_own_outcome():
    rng = np.random.default_rng(42)
    ids = np.array([f"P{i}" for i in range(120)])
    x = rng.normal(size=(120, 5))
    y = rng.uniform(size=120)
    p = np.full(120, 0.5)
    first = folded_errors(ids, p, y, x)
    y[0] = 1.0 - y[0]
    second = folded_errors(ids, p, y, x)
    assert all(v[0] == second[n][0] for n, v in first.items())


def test_strict_second_stage_never_mixes_first_stage_fit_sources():
    from repeat_turnover_conserved_error import within_original_folds
    from repeat_turnover_multichemistry_fit import calibration_folds

    rng = np.random.default_rng(42)
    ids = np.array([f"P{i}" for i in range(180)])
    x = rng.normal(size=(180, 4))
    y = rng.uniform(size=180)
    base = np.full(180, 0.5)
    first = within_original_folds(ids, base, y, x)
    groups = calibration_folds(ids)
    changed = groups != groups[0]
    y[changed] = 0.99
    base[changed] = 0.99
    second = within_original_folds(ids, base, y, x)
    assert all(v[0] == second[n][0] for n, v in first.items())
