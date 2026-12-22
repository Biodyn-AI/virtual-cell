"""Protect online exposure of completion events in independent trajectories."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dynamics_phase_duration_data import peer_clock


def test_strictly_prior_external_lineages():
    records = [
        ("own", 5.0, 4.0),
        ("old", 7.0, 2.0),
        ("equal", 10.0, 1.0),
        ("future", 13.0, 20.0),
    ]
    val, n = peer_clock(records, "own", 10.0)
    assert n == 1 and np.isclose(val, 2)
    assert peer_clock(records, "own", 6.0)[1] == 0
