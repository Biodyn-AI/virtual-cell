from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_pair_visits_cannot_use_unobserved_second_plate_read():
    from hms_vehicle_growth_data import paired

    plates = {"L1": {"hours": [2., 14., 23.], "counts": [10., 20., 30.]},
              "L2": {"hours": [3., 15.], "counts": [30., 40.]}}
    t, v = paired(plates)
    np.testing.assert_allclose(t, [2.5, 14.5])
    np.testing.assert_allclose(v, [20., 30.])


def test_target_interpolates_separately_with_no_extrapolation():
    from hms_vehicle_growth_data import interpolate

    assert interpolate([46., 49.], [100., 160.], 48.) == 140.
    with pytest.raises(ValueError):
        interpolate([46., 47.], [100., 160.], 48.)


def test_same_study_prediction_excludes_held_future_and_respects_requested_origin():
    from hms_vehicle_growth_score import held_donors

    origin = {"A": 10., "B": 20., "C": 40.}
    truth = {r: {"observed": [x], "log_interpolated_counts_at_anchor": {"A": 40., "B": 25., "C": 20.}}
             for r, x in (("A", 1000.), ("B", 40.), ("C", 160.))}
    registered = held_donors(origin, truth, False)
    aligned = held_donors(origin, truth, True)
    np.testing.assert_allclose(registered["A"], [10 * np.sqrt(8.)])
    np.testing.assert_allclose(aligned["A"], [20.])
    truth["A"]["observed"] = [1.e6]
    np.testing.assert_allclose(held_donors(origin, truth, True)["A"], aligned["A"])
