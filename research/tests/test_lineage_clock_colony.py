from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_local_source_events_must_precede_the_current_decision():
    from lineage_clock_colony import past_indices
    import numpy as np

    ended = np.array([10, 21, 32, 43])
    intervals = np.array([9, 18, 20, 19])
    groups = np.array(["A", "A", "B", "A"])
    mask, same = past_indices(ended, intervals, groups, {"born": 8, "age": 18, "group": "A"})
    assert mask.tolist() == [False, False, False, False]
    mask, same = past_indices(ended, intervals, groups, {"born": 20, "age": 12, "group": "A"})
    assert mask.tolist() == [False, True, True, False] and same.tolist() == [False, True, False, False]
