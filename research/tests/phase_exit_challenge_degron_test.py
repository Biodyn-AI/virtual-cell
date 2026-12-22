from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_shortening_exit_time_reduces_race_mitosis_probability():
    from phase_exit_challenge_degron import survive

    exit_time = np.array([1.0, 2.0, 3.0, 4.0])
    weight = np.ones(4) / 4
    out = survive(np.array([2.5]), exit_time, weight, 1.0)
    faster = survive(np.array([2.5]), exit_time, weight, 0.5)
    assert out[0] == pytest.approx(0.5)
    assert faster[0] == pytest.approx(0.0)
