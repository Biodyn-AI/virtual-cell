from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_two_count_interface_reproduces_held_forecasts_and_donor_exclusion():
    from hms_vehicle_growth_predict import predict
    from lineage_clock import load

    results = Path(__file__).resolve().parents[1] / "results"
    first = load(results / "hms_vehicle_growth_prefix.json.gz")["recordings"]["20310"]
    observed = load(results / "hms_vehicle_growth_observed48.json.gz")["recordings"]
    peers = [(row["log_interpolated_counts_at_anchor"]["20310"], row["observed"][-1])
             for name, row in observed.items() if name != "20310"]
    previous, last = zip(*[(first[k][0], first[k][-1]) for k in ("hours", "counts")])
    report = predict(previous, last, 48, peers, results)
    saved = load(results / "hms_vehicle_growth_frozen.json.gz")["recordings"]["20310"]["predictions"]
    assert report["external_and_recent"] == pytest.approx(saved["half_external_half_own_log_rate"][-1])
    assert report["matched_peers"] == pytest.approx(3613, abs=1)


def test_later_forecast_reproduces_registered_linear_prediction():
    from hms_vehicle_growth_predict import predict

    report = predict((23.025,2193), (47.47,6082.5), 72, [], None)
    assert report["recent_linear"] == pytest.approx(9986, abs=1)
    assert "external_and_recent" not in report


def test_no_forecast_with_an_invalid_peer():
    from hms_vehicle_growth_predict import predict

    with pytest.raises(ValueError):
        predict((24,200), (48,400), 72, [(0, 700)], None)
