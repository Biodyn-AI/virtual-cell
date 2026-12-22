import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dry_mass_brno_features import project


def test_separate_native_calibration_cannot_read_other_treatment_or_impute_missing_endpoint():
    meta = {
        "sequence": "DU145_do_1",
        "acquisition_start": "2018-01-17T14:00:00",
        "frame_interval_s": "180",
        "n_deposited_frames": "81",
        "first_acquired_frame_in_deposit": "10",
    }
    a = np.ones(81)
    values = np.arange(81.0) + 2
    cell = SimpleNamespace(Area=a, Mass=values.copy())
    early, summary = project([cell], meta, "early")
    assert (
        len(early) == 1 and early[0]["mass4"] == 42 and summary["native_frames"] == 81
    )
    cell.Mass[80] = 72000
    assert project([cell], meta, "early") == (early, summary)
    with pytest.raises(ValueError, match="calibration"):
        project([cell], meta, "calibration")
    cell.Mass[80] = np.nan
    assert project([cell], meta, "held")[0][0]["mass_at_4h"] is None
