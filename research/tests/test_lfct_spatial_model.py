import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_spatial_lineage_accounts_for_new_daughters_and_track_loss():
    from lfct_spatial_model import records
    view = {"width": 200, "height": 100, "counts": [2, 3, 3], "spots": [
        [0, 1, 3, 40], [0, 2, 100, 40], [1, 3, 100, 39], [1, 4, 102, 41],
        [1, 5, 7, 40], [2, 6, 104, 40], [2, 7, 100, 40], [2, 8, 9, 40]],
        "edges": [[2, 3], [2, 4], [3, 6], [4, 7], [5, 8]]}
    observations = records(view)
    assert observations["events"].tolist() == [[0,1,0,0,2],[0,0,0,0,1],
                                              [1,0,1,0,0],[1,0,1,0,0],[1,1,0,0,0]]
    assert observations["incoming"] == [0, 1]
    assert sum(observations["present"].values()) == 3


def test_toy_population_preserves_mass_in_exit_free_division():
    from lfct_spatial_model import project
    model = {"div_constant": .1, "exit": [0.,0.], "exit_constant": 0., "movement": np.eye(2),
             "daughter": np.eye(2), "arrivals": [0.,0.], "div_scale": 1.}
    pred = project({(0,0,0): 4, (1,1,0): 6}, model, [1,2], "constant")
    assert pred == pytest.approx([11, 12.1])


def test_disconnected_and_gap_links_preserve_count_identity():
    from lfct_spatial_model import records
    view = {"width": 90, "height": 60, "counts": [1,1,1], "spots": [
        [0,1,45,30],[1,2,45,30],[2,3,45,30]], "edges": [[1,3]]}
    obs=records(view)
    assert obs["events"][:,-1].tolist() == [2,2]
    assert obs["incoming"] == [2,0]


def test_event_score_counts_only_the_registered_future_window():
    from lfct_spatial_score import score_events
    model = {"exit": [.01,.2], "exit_constant": .1,"div_scale":1., "div_constant":.02}
    events = {"events": np.array([[191,0,0,2,2], [192,0,0,1,1], [193,1,1,8,2], [195,0,0,2,0]]),
              "distance": np.array([10,72,3,54])}
    metrics = score_events(events, model, 192)
    assert metrics["by_zone"] == [[1,1,0],[0,0,1]]
    assert metrics["terminal_auc"]["edge_distance"] == 1
    assert metrics["terminal_auc"]["constant"] == .5
