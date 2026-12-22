import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_hill_recovers_two_reference_doses_and_saturates():
    from acute_reporter_transfer import signal_at_dose

    hill = lambda d: 4 * d / (5 + d)
    assert signal_at_dose(hill(1), hill(100), 2, "hill") == pytest.approx(hill(2))
    assert signal_at_dose(hill(1), hill(100), 1e4, "hill") == pytest.approx(hill(1e4))


def test_log_dose_interpolation_and_bounded_shape():
    from acute_reporter_transfer import signal_at_dose, scale_response

    assert signal_at_dose(0.1, 0.9, 10, "log_linear") == pytest.approx(0.5)
    assert signal_at_dose(0.1, 0.9, 1000, "log_linear") == 0.9
    assert scale_response(1, 0) == 0
    assert scale_response(1, 1) == 1
    with pytest.raises(ValueError):
        scale_response(1, -0.5)


def test_time_matched_native_excess_requires_interpretable_high_response():
    from acute_reporter_transfer import native_ratio

    assert native_ratio(10, 14, 12) == pytest.approx(0.5)
    assert native_ratio(10, 10, 12) is None
