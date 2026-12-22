from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_equal_clock_cdf_half_and_phase_exposure_changes_risk():
    from phase_exit_challenge import race

    # Two independent uniforms on [2,3] win equally often at phase entry.
    x = np.linspace(2.0005, 2.9995, 1000)
    p = np.ones(1000) / 1000
    assert race(x, p, x, p) == pytest.approx(0.5, abs=0.001)
    assert race(x, p, x, p, elapsed=1.0) == pytest.approx(0.0)


def test_threshold_crossing_shift_tracks_supplied_protein_ratio():
    from phase_exit_challenge import timing_shift

    assert timing_shift(8, 2, 1) == pytest.approx(-8.0)
    assert timing_shift(8, 2, 2) == pytest.approx(0.0)


def test_percent_and_fraction_sheet_encodings_agree():
    from phase_exit_challenge import replicate_fraction

    assert np.allclose(
        replicate_fraction("HU", [25.0, 51.0, 99.0]),
        replicate_fraction("thymidine", [0.25, 0.51, 0.99]),
    )
