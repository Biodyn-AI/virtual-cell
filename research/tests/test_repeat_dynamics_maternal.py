from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dynamics_maternal_data import physical_recording, extended_visits
from repeat_dynamics_maternal import maternal_scale


def test_physical_recording_uses_file_plates_even_if_importer_lists_mixed_groups():
    assert physical_recording("AU00601_A3_1_V4") == "AU00601"
    assert physical_recording("AU00801_A3_2_V4") == "AU00801"


def test_mother_clock_requires_a_past_completed_maternal_duration():
    x, y, index = extended_visits(
        np.array([[16.0, 1, 22.0, 1, 32.0], [8.0, 1, 14.0, 1, np.nan]])
    )
    assert (x[index[:, 0] == 0, 2] == 32.0).all()
    assert np.isnan(x[index[:, 0] == 1, 2]).all()
    np.testing.assert_allclose(
        maternal_scale(np.array([np.nan, 20.0, 40.0]), 20.0, 0.5),
        [1.0, 1.0, np.sqrt(2.0)],
    )


def test_landmark_cox_keeps_partial_followup_and_ends_the_risk_window():
    from repeat_dynamics_survival import risk_records

    p = np.array([[10.0, 0, 16.0, 1], [16.0, 1, 16.0, 1]])
    x, t, e = risk_records(p)
    assert np.any((x[:, 0] == 8) & (t == 2) & (e == 0))
    assert np.max(t) <= 6
    assert np.any((x[:, 0] == 12) & (t == 4) & (e == 1))
