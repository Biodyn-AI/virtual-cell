from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mammary_clock_external import landmark, window, interval_probability


def test_last_known_frame_and_strictly_future_division():
    signal = np.arange(100, dtype=float)
    origin = landmark(signal, "cell", "inc", 12., 90, 0)
    assert origin["event"] is True
    assert origin["cdk2"] == 58.
    assert origin["cdk2_prior"] == 43.
    assert landmark(signal, "cell", "inc", 12., 90, 1)["event"] is False
    assert landmark(signal, "cell", "inc", 12., 60, 0) is None


def test_external_window_respects_finite_negative_readings():
    measured = np.array([99., -1., 0., np.nan, .2, 4., 1000.])
    assert window(measured,5) == (0.1, 4)
    assert window(measured,5,positive=True) == (None,2)


def test_conditional_cycle_mass_uses_left_open_endpoint():
    law = {"times":[6.,12.,18.,24.],"event_mass":[.1,.2,.3,.4],"tail":0.}
    assert interval_probability(law,12) == pytest.approx(.3/.7)
    assert interval_probability(law,30) == .5


def test_twenty_minute_retinal_clock_uses_physical_one_hour_window():
    signal = np.arange(100, dtype=float)
    origin = landmark(signal, "cell", "inc", 12., 54, 0, frames_per_hour=3)
    assert origin["event"]
    assert origin["cdk2"] == 35.
    assert origin["cdk2_prior"] == 26.
    assert origin["current_valid_n"] == 3


def test_held_group_age_excludes_held_target_labels():
    from mammary_clock_external_neighbors import held_group_age
    rows=[{"age":12,"group":"A","event":False},{"age":12,"group":"B","event":True},
          {"age":18,"group":"A","event":False}]
    first=held_group_age(rows)
    rows[0]["event"]=True
    assert first[0]==held_group_age(rows)[0]==.75
    assert first[2]==.5


def test_scored_row_keeps_real_age_when_model_is_also_named_age(monkeypatch):
    import mammary_clock_external_history as history
    rows=[{"id":f"inc/{i}","group":"inc","age":12,"cdk2":.8,"cdk2_prior":.6,"event":bool(i)}
          for i in range(2)]
    monkeypatch.setattr(history,"probabilities",lambda rows,model:{k:np.full(len(rows),.3)
                        for k in ("age","level","velocity")})
    saved=history.compare(rows,{})["predictions"][0]
    assert saved["age"]==12
    assert saved["probabilities"]["age"]==.3
