import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dry_mass_brno import physical_mass, recording_parts, requested_frames


def test_native_calibration_integrates_summed_pixel_density_over_physical_area():
    labels = np.array([[0, 1, 1], [2, 1, 2]])
    qpi = np.array([[np.nan, 1.0, 2.0], [9.0, 3.0, 1.0]])
    out = physical_mass(qpi, labels, [1, 2, 7])
    assert np.isclose(out[1], 6 / 2.5464) and np.isclose(out[2], 10 / 2.5464)
    assert 7 not in out
    qpi[0, 1] = np.nan
    assert 1 not in physical_mass(qpi, labels, [1])


def test_late_born_cells_cannot_open_another_cells_held_mass_at_shared_clock():
    first = {3: 0, 4: 40}
    early = requested_frames(first, "early")
    late = requested_frames(first, "late")
    assert early[80] == [(4, 4)]
    assert late[80] == [(3, 5)]
    assert (3, 5) not in [q for z in early.values() for q in z]


def test_fields_and_calibration_arms_are_source_identities():
    assert recording_parts("PNT1A_do_6") == ("PNT1A", "do", 6, "test")
    assert recording_parts("LNCaP_st_2") == ("LNCaP", "st", 2, "calibration")
    with pytest.raises(ValueError):
        recording_parts("unknown_x_1")
