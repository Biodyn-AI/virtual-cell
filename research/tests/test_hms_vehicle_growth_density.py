import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_recovers_a_logistic_path_at_irregular_times():
    from hms_vehicle_growth_density import project

    rate = .035
    def count(t):
        return 1000 / (1 + 4 * np.exp(-rate * t))

    forecasts = project(2, count(2), 22.8, count(22.8), 48, rate)
    assert forecasts["density_limited"] == pytest.approx(count(48))
    assert forecasts["recent_exponential"] > count(48)


def test_limits_for_flat_declining_and_faster_than_published_growth():
    from hms_vehicle_growth_density import project

    rate = np.log(2) / 24
    assert project(0, 30, 24, 25, 48, rate)["density_limited"] == pytest.approx(25)
    assert project(0, 30, 24, 30, 48, rate)["density_limited"] == pytest.approx(30)
    assert project(0, 12, 24, 30, 48, rate)["density_limited"] == pytest.approx(60)


@pytest.mark.parametrize("args", [(24,10,24,12,48,.03), (0,10,25,12,24,.03),
                                  (0,0,24,12,48,.03), (0,10,24,12,48,np.nan)])
def test_invalid_landmarks_are_rejected(args):
    from hms_vehicle_growth_density import project

    with pytest.raises(ValueError):
        project(*args)


def test_day_two_forecast_uses_last_pre_cutoff_visit_from_each_day():
    from hms_vehicle_growth_density_benchmark import freeze

    traces = {"recordings": {"A": {"hours": [2, 22.4, 24.3, 46.6], "counts": [25, 40, 47, 70]}}}
    day_one = {"recordings": {"A": {"hours": [2, 22.4], "counts": [25, 40]}}}
    row = freeze(traces, 72, day_one)["recordings"]["A"]
    assert row["previous"] == [22.4, 40]
    assert row["last"] == [46.6, 70]
    traces["recordings"]["A"]["hours"].append(48.1)
    traces["recordings"]["A"]["counts"].append(75)
    with pytest.raises(ValueError, match="cutoff"):
        freeze(traces, 72, day_one)


def test_benchmark_excludes_receiving_outcome_from_donor_baseline():
    from hms_vehicle_growth_density_benchmark import evaluate

    rows = {name: {"last": [24, 10], "predictions": {"persistence": 10}} for name in "ABC"}
    donors = {name: {other: 10 for other in "ABC" if name != other} for name in "ABC"}
    scored = evaluate({"target_hour": 48, "recordings": rows}, {"A": 500, "B": 20, "C": 80}, donors)
    assert scored["recordings"]["A"]["predictions"]["other_recordings"] == pytest.approx(40)
