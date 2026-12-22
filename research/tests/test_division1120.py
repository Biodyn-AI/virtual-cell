import numpy as np
import pytest

from scripts.division1120 import features, outcomes, verify_clock


def test_history_rejects_gap_and_uses_no_future():
    past = [{1: np.array([i, 0, np.log(4)]), 2: np.array([0, i, np.log(4)])} for i in range(13)]
    del past[8][2]
    ids, x = features(past)
    assert ids == [1]
    np.testing.assert_allclose(x, [[0, 0, 0, 0, 1.5, 1.5, 6, 0, 1]])
    with pytest.raises(ValueError):
        features(past + [{}])


def test_clocks_reject_gap_and_disagreement():
    relative = np.arange(37) * 600.
    absolute = relative + 12345.
    assert verify_clock(relative, absolute)['duration_seconds'] == 21600.
    with pytest.raises(ValueError):
        verify_clock(relative, absolute + (relative > 1000) * 2)
    with pytest.raises(ValueError):
        verify_clock(relative * 2, absolute * 2)


def test_exit_is_not_condition_for_split_and_daughters_need_adjacent_frame():
    ids = [{1, 2, 3} for _ in range(13)] + [{3, 4, 5} for _ in range(24)]
    lineage = [(1, 0, 12, 0), (2, 0, 12, 0), (3, 0, 36, 0), (4, 13, 36, 1), (5, 13, 36, 1)]
    y, lost, splits = outcomes(lineage, ids, [(12, 1), (12, 2), (12, 3)])
    assert y.tolist() == [1, 0, 0] and lost == 1 and splits == 1
    with pytest.raises(ValueError):
        outcomes(lineage[:-1] + [(5, 13, 36, 2)], ids, [(12, 1)])
    with pytest.raises(ValueError):
        outcomes(lineage[:-1] + [(5, 14, 36, 1)], ids, [(12, 1)])


def test_mixed_forecasts_scored_against_all_pairs():
    from scripts.division1120_score import scores
    labels = ['zero', 'one', 'transfer']
    y = np.array([0, 0, 1, 0, 1])
    pred = np.tile([0., 1., .4], (5, 1))
    report = scores(pred, labels, y)
    assert report['alternatives'] == 11
    assert report['best_brier'] == pytest.approx(.24)
    assert report['transfer_brier'] == pytest.approx(.24)


def test_unstable_track_spans_expose_zero_eligible_events_without_evaluation():
    from scripts.division1120_score import feasibility
    rows = [(1, 0, 36, 0), (2, 12, 14, 0), (3, 15, 36, 2), (4, 15, 36, 2)]
    masks = [{i for i, start, end, _ in rows if start <= t <= end} for t in range(37)]
    masks[19].remove(1)
    report = feasibility(rows, masks, [(12, 1)])
    assert report['binary_links'] == 1
    assert report['linked_parent_spans_frames'] == [3]
    assert report['eligibility']['12']['nominal_binary_splits'] == 0
    assert report['gapped_tracks'] == 1 and report['internal_missing_frames'] == 1
