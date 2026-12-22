import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_prefix_features_cannot_change_when_later_state_is_changed():
    from lineage_clock import features

    track = {
        "parent": "a",
        "id": "a",
        "frame": np.arange(50),
        "phase": np.array(["G1"] * 20 + ["S"] * 30),
        "area": np.linspace(10, 20, 50),
    }
    first = features(track, 24)
    track["phase"][25:] = "M"
    track["area"][25:] = 10000
    assert first == features(track, 24)
    assert first["stage_h"] == 4 / 12 and not first["known_birth"]


def test_fate_needs_two_daughters_or_sufficient_followup():
    from lineage_clock import label

    tracks = {"a": {"frame": [0, 18]}, "b": {"frame": [19, 40]}, "c": {"frame": [19, 39]}}
    assert label("a", 12, tracks, {"a": ["b", "c"]}) == 1
    assert label("a", 12, tracks, {"a": ["b"]}) is None
    assert label("b", 12, tracks, {}) == 0


def test_observed_previous_interval_cannot_use_reappearance_or_later_child():
    from lineage_clock import label, observed_by

    tracks = {"a": {"frame": [0, 20, 48]}, "b": {"frame": [23]}, "c": {"frame": [24]}, "d": {"frame": [31]}}
    assert label("a", 0, tracks, {}) == 0
    assert observed_by("a", 0, tracks, {}) is None
    assert observed_by("a", 0, {"a": {"frame": [0, 20]}}, {}) is None
    assert observed_by("a", 0, tracks, {"a": ["b", "c", "d"]}) == 1
    assert observed_by("c", 0, tracks, {}) == 0
