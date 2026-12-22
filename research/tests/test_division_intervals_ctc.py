import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_binary_split_must_have_two_immediate_daughters_and_unknown_tracks_are_censored():
    from division_intervals_ctc import lineage, verdict

    table = {1: (0, 3, 0), 2: (4, 8, 1), 3: (4, 5, 1), 4: (8, 20, 3), 5: (15, 18, 0)}
    details = lineage(table)
    assert details[1]["event"] == 4 and details[2]["known_birth"]
    assert not details[4]["known_birth"] and details[3]["event"] is None
    assert verdict(details[3], 4, 4) == (None, 1)
    assert verdict(details[1], 1, 3) == (1, 3)
    assert verdict(details[4], 8, 4) == (0, 4)


def test_ipcw_ignores_an_unresolved_exit_without_counting_it_as_no_division():
    from division_intervals_ctc import censor_weights

    y = np.array([1.0, np.nan, 0.0, 0.0])
    w = censor_weights(y, np.array([1, 2, 4, 4]), np.array([True] * 4), 4)
    np.testing.assert_allclose(w, [1, 0, 1.5, 1.5])


def test_entering_a_movie_is_a_different_risk_set_from_a_measured_birth():
    from division_intervals_ctc import prevalent_residuals

    # A uniformly timed birth after entry cannot put all residual mass at 20 h.
    t = prevalent_residuals(np.full(256, 20.0), np.random.default_rng(44))
    assert t.min() >= 0 and t.max() <= 20 and 8 < t.mean() < 14


def test_prefix_retains_run_history_and_even_a_later_nonbinary_link_cannot_change_an_observed_birth():
    from division_intervals_ctc import lineage, truncate

    tracks = {1: (0, 3, 0), 2: (4, 8, 1), 3: (4, 7, 1), 4: (10, 11, 1)}
    assert lineage(truncate(tracks, 4))[2]["known_birth"] == lineage(tracks)[2]["known_birth"]
