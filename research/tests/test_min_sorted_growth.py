from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


@pytest.mark.parametrize("half_time", [None, 6, 12, 24])
def test_fitted_fraction_recovers_exact_population_and_anchors_origin(half_time):
    from min_sorted_growth import mixture_forecast
    r, p = np.log(2)/19, .37
    t = np.array([0,23.8,47.8])
    rest = np.ones(3)
    if half_time:
        k = np.log(2)/half_time
        rest = (k*np.exp(r*t)+r*np.exp(-k*t))/(r+k)
    counts = 55*(p*np.exp(r*t)+(1-p)*rest)
    predictions, fraction = mixture_forecast(23.8, counts[0], counts[1], r, half_time, t[1:])
    assert fraction == pytest.approx(p)
    assert predictions == pytest.approx(counts[1:])


def test_faster_than_donor_clips_to_cycling_and_still_anchors():
    from min_sorted_growth import mixture_forecast
    pred, fraction = mixture_forecast(24, 8, 24, np.log(2)/24, None, np.array([24.,48.]))
    assert fraction == 1
    assert pred == pytest.approx([24,48])


def test_prefix_forecast_invariant_to_future_count_and_future_nan():
    from min_sorted_growth import prefix_forecast
    t = np.array([.2, 12, 24, 36, 48])
    first = prefix_forecast(t,[4,8,16,32,64],{"donor":.03})
    second = prefix_forecast(t,[4,8,16,np.nan,8e5],{"donor":.03})
    assert first == second
    assert first["predictions"]["linear"]["48"] == pytest.approx(16+12*24/23.8)
    assert first["predictions"]["recent_exponential"]["48"] == pytest.approx(64)


def test_interpolation_forbids_wide_gaps_and_extrapolation():
    from min_sorted_growth import supported_count
    t = np.array([24., 47., 49., 54.])
    n = [11., 20., 30., 50.]
    assert supported_count(t,n,48) == pytest.approx(25)
    assert supported_count(t,n,51) is None
    assert supported_count(t,n,55) is None
    assert supported_count(t,[11.,20.,0,50.],48) is None


def test_peer_target_never_uses_held_or_wrong_arm():
    from min_sorted_growth import peer_fold
    folds = {"high:1":9000, "high:2":2, "high:3":8, "low:1":3, "low:2":12}
    assert peer_fold("high:1",["high:2","high:3"],folds) == pytest.approx(4)
    with pytest.raises(ValueError,match="held"):
        peer_fold("high:1",list(folds),folds)
    assert peer_fold("high:1",["low:1","low:2"],folds) == pytest.approx(6)
    folds["high:3"] = None
    assert peer_fold("high:1",["high:2","high:3"],folds) is None
