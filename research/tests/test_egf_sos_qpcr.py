from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_registered_clocks_exclude_calibrating_zero_keep_signed_downturn_and_report_tied_peaks():
    from score_egf_sos_transfer import compare_clock

    observed = {0: 0., 15: 1., 30: 2., 45: 2., 60: -.5}
    forecast = {0: 0., 15: 0., 30: 2., 45: 1., 60: .5}
    summary = compare_clock(observed, forecast)
    assert summary['n'] == 4
    assert summary['fitted_mae'] == pytest.approx(.75)
    assert summary['constant_mae'] == pytest.approx(1.375)
    assert summary['matching_signs'] == 2
    assert summary['observed_peak_minutes'] == [30, 45]
    assert summary['predicted_peak_minutes'] == [30]


def test_unmatched_repeated_or_nonnumeric_clock_cannot_enter_comparison():
    from score_egf_sos_transfer import compare_clock

    with pytest.raises(ValueError):
        compare_clock({0: 0., 30: 1.}, {0: 0., 20: 1.})
    with pytest.raises(ValueError):
        compare_clock({0: 0., 30: float('nan')}, {0: 0., 30: 1.})


def test_mean_polyline_coordinates_recovered_while_dots_at_each_clock_are_excluded():
    import numpy as np
    from score_egf_sos_transfer import mean_line

    ink = np.zeros((100, 150), dtype=bool)
    for x in range(11, 110):
        y = 78 - (x-10) if x < 50 else 38 + .5*(x-50)
        ink[round(y), x] = True
    ink[63:69, 48:52] = True
    readings = mean_line(ink, [0, 40, 100], (10., 1.), (78., -10.), (0, 100), 5)
    assert readings['centers'] == pytest.approx({0: 0., 40: 4., 100: 1.}, abs=.01)
    assert max(max(v)-min(v) for v in readings['sides'].values()) < .01
