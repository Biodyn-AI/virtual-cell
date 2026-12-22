"""Different hindsight selection rules must keep their own denominators."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import paper_protein_scope as scope


@pytest.mark.parametrize("swap, marker_wins, donor_wins", [(False, 0, 2), (True, 2, 0)])
def test_select_after_averaging_the_other_axis(swap, marker_wins, donor_wins):
    # Both rivals cost five on average. Each is better for its own column.
    scores = np.array([[[1.0, 9.0, 4.0], [9.0, 1.0, 4.0]]] * 2)
    if swap:
        scores = scores.swapaxes(0, 1)
    summary = scope.compare(scores.mean(0), scores.mean(1), ["a", "b", "population"], ["x", "y"])
    assert summary["cohort"]["gain_pct"] == pytest.approx(20)
    assert summary["markers_won"] == marker_wins
    assert summary["participants_won"] == donor_wins
    assert summary["participant_min_gain_pct"] == pytest.approx(20 if donor_wins else -300)


def test_ties_do_not_count_as_wins():
    scores = np.ones((3, 2))
    summary = scope.compare(scores, scores, ["x", "population"], ["a", "b", "c"])
    assert summary["markers_won"] == summary["participants_won"] == 0


def test_exclude_both_directions_but_keep_nominee_and_partial_names():
    labels = ["a", "b+population", "population+a", "population_x+a", "population"]
    assert scope.exclude_pairs(labels) == ["a", "population_x+a", "population"]


def test_saved_counts_and_losses_match_paper_comparisons():
    evidence = json.loads(Path("results/paper_protein_scope.json").read_text())
    earlier = json.loads(Path("results/paper_protein.json").read_text())
    for site, fields in evidence["sites"].items():
        old = earlier["sites"][site]
        for key, previous in old["original_scores"].items():
            current = fields[key]
            assert current["rivals"] == previous["entries"] - 1
            assert current["cohort"]["gain_pct"] == pytest.approx(previous["gain_pct"], abs=1e-10)
            assert current["cohort"]["winner"] == previous["winner"]
            assert current["participants_won"] <= previous["better_donors"]
        assert fields["conventional"]["markers_won"] == 7
        assert fields["conventional"]["participants_won"] == old["participants"]
        if "complete" in fields:
            reduced = fields["without_population_pairs"]
            assert reduced["rivals"] == fields["complete"]["rivals"] - 136
            assert reduced["markers_won"] >= fields["complete"]["markers_won"]
        else:
            assert "without_population_pairs" not in fields
