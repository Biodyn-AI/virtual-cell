from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_empirical_state_forecast_conditions_on_current_phase_only():
    from lineage_clock_h9 import direct

    phases = np.array([[4.0, 4.0, 4.0, 1.0], [3.0, 3.0, 3.0, 3.0]])
    assert direct(phases, "G2", 2.0, 2.0) == 0
    assert direct(phases, "G2", 3.0, 2.0) == 1
    assert direct(phases, "G1", 0.0, 2.0) == 0
