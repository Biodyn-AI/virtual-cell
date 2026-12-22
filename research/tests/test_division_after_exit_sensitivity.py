from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from division_after_exit_sensitivity import at_risk


def test_untimed_fates_and_equality_at_the_checkpoint():
    rows = [{"id": 1, "hour": 3}, {"id": 1, "hour": 9}, {"id": 2, "hour": 9}]
    assert np.array_equal(at_risk(rows, {1: 9., 2: None}), [True, False, True])
