import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_abundance import pool_features
from repeat_turnover_perturbation_abundance_external import early_fields, make_design


def test_new_and_old_study_channels_use_only_requested_six_hour_acquisition():
    cols = [
        "Ratio H/M LMH_VEH_T06_R1",
        "Intensity L LMH_VEH_T06_R1",
        "Intensity M LMH_VEH_T06_R1",
        "Intensity H LMH_VEH_T06_R1",
        "Intensity H LMH_VEH_T24_R1",
    ]
    assert early_fields(cols, ["Ratio H/M LMH_VEH_T06_R1"], "M") == [(0, 2, 3)]
    with pytest.raises(ValueError):
        early_fields(cols, ["Ratio H/M LMH_VEH_T24_R1"], "M")


def test_four_donor_pool_uses_all_sixteen_physical_combinations():
    rows = [["A", "PEPTIDEK", a, d, 5, 7] for a in range(2) for d in range(4)]
    tab = pd.DataFrame(
        rows, columns=["gene", "sequence", "arm", "rep", "light", "heavy"]
    )
    x, _, _ = pool_features(tab, ["A"])
    assert x[0, -1] == 16


def test_imputation_uses_only_permitted_local_calibration_genes():
    early = np.ones((4, 2, 3)) * 0.75
    x = np.arange(32, dtype=float).reshape((4, 8))
    x[:, 1] = np.nan
    x[2, 0] = np.nan
    _, a = make_design(early, x, np.array([True, True, False, False]))
    x[3] = 5000
    _, b = make_design(early, x, np.array([True, True, False, False]))
    np.testing.assert_array_equal(a[:3], b[:3])
    assert np.isfinite(a).all() and a[2, 7] == 4
