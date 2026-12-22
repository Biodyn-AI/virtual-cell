import numpy as np

from repeat_erk_background import background_pixels, matched_changes, sampled_pulses


def test_selects_first_and_last_eligible_pulse_for_each_dose():
    info = {
        "pulses": [10, 40, 70, 100, 130, 160, 190],
        "levels": [1, 2, 1, 1, 2, 1, 2],
        "events": {"calibration": [10, 40, 70, 100, 130, 160], "held": [190]},
    }
    assert sampled_pulses(info) == [10, 40, 130, 160]


def test_offset_is_measured_away_from_known_cells_and_handles_no_free_grid():
    raw = np.full((120, 120), 510)
    raw[55:65, 55:65] = 900
    bg = background_pixels(raw, np.array([[60.0, 60.0]]))
    assert bg["background_median"] == 510 and bg["distant_pixels"] >= 256
    tiny = background_pixels(raw[:12, :12], np.array([[6.0, 6.0]]))
    assert np.isnan(tiny["background_median"])


def test_same_cell_comparison_excludes_nonpositive_corrected_readings():
    four = np.array([[110.0, 112.0, 114.0, 106.0], [100.0, 100.0, 100.0, 95.0]])
    ok, raw, corrected = matched_changes(four, [100.0, 100.0, 100.0, 100.0])
    assert ok.tolist() == [True, False]
    np.testing.assert_allclose(raw, [np.log2(112 / 106)])
    np.testing.assert_allclose(corrected, [1.0])
