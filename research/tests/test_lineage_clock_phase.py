from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_sequential_stage_forecast_consumes_each_required_transition():
    from lineage_clock_phase import probability

    # In frames each next phase lasts exactly two, producing a four-step delay at G2.
    law = {"kind": "km", "time": [2], "survival": [0.0]}
    phases = {s: law for s in ("G1", "S", "G2", "M")}
    assert probability("G2", 0, phases, 3) == pytest.approx(0.0)
    assert probability("G2", 0, phases, 4) == pytest.approx(1.0)
    assert probability("G2", 1, phases, 3) == pytest.approx(1.0)


def test_initial_m_phase_in_daughter_is_not_an_observed_mitosis():
    from lineage_clock_phase import episodes

    t = {
        "id": "a",
        "parent": "m",
        "frame": np.arange(10),
        "phase": np.array(["M"] * 2 + ["G1"] * 3 + ["S"] * 3 + ["G2"] * 2),
    }
    out = episodes({"a": t})
    assert out["M"] == []
    assert out["G1"] == [(3, True)]
    assert out["G2"] == [(1, False)]
