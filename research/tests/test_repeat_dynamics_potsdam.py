"""Protect complete-family holdouts in the independent Potsdam experiment."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dynamics_potsdam import founder, partition


def test_family_never_crosses_calibration_boundary():
    parents = {1: 0, 2: 0, 3: 1, 4: 3, 5: 0, 6: 0, 7: 5, 8: 0, 9: 0}
    assert founder(4, parents) == 1
    roots = np.array([founder(i, parents) for i in parents])
    is_cal = partition(roots)
    assert not set(roots[is_cal]).intersection(roots[~is_cal])
    assert np.all(is_cal == partition(roots[::-1])[::-1])
