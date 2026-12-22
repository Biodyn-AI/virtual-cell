import numpy as np
import pytest

from scripts.paper_mechanism import components, contrasts, metrics


def test_overlapping_annotations_form_disjoint_blocks():
    groups = components(
        ["A", "B", "C", "D", "E"], {"A": ["1"], "B": ["2", "1"], "C": ["2"], "D": []}
    )
    assert groups[:3].tolist() == [0, 0, 0]
    assert len(set(groups)) == 3


def test_top_tie_is_scored_once():
    scores = metrics(np.array([1, 0, 1]), np.array([0.9, 0.9, 0.1]), np.ones(3))
    assert scores["ap"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert scores["balanced_accuracy"] == 0.25
    assert (scores["tp"], scores["fp"]) == (1, 1)


def test_partial_or_duplicated_panel_cannot_pass():
    row = {
        "model": "1022.coupled",
        "panel": "abc_coding",
        "comparison": "zero",
        "gain_pct": "0",
        "loss": "1",
        "rival_loss": "1",
        "lower_97_5": "-1",
        "upper_97_5": "1",
        "omission_min": "-1",
    }
    with pytest.raises(ValueError):
        contrasts([row])
    with pytest.raises(ValueError):
        contrasts([row, row])


def test_component_resampling_retains_which_draws_omitted_the_largest():
    from scripts.paper_mechanism import resample

    intervals, audit = resample(
        lambda w: 1.0 if w[0] else -1.0, np.array([0, 0, 1]), 512, 55
    )
    assert intervals == [-1.0, 1.0]
    assert 0 < audit["omitted"] == audit["negative_when_omitted"] < 512
    assert audit["negative_when_present"] == 0
