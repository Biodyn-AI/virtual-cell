from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_crossstudy_raw_audit import positions, run


def test_registered_well_names_scale_to_the_full_observed_plate():
    p = positions(pd.Index(["A01", "AA01", "A25", "AA25"]))
    np.testing.assert_array_equal(p, [[-1, -1], [1, -1], [-1, 1], [1, 1]])


def test_raw_targets_need_the_joint_two_budget_release(tmp_path):
    with pytest.raises(ValueError, match="Both held outcomes"):
        run(tmp_path)
