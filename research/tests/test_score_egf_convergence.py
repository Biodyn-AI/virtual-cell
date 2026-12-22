from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_egf_convergence import panel_score


def test_average_clocks_within_genes_and_count_equal_weighted_genes():
    observed = {"a": [1, 1], "b": [2, 0]}
    predicted = {"dynamic": {"a": [1, 0], "b": [2, 0]}}
    score = panel_score(observed, predicted, ["a"])
    assert score["panels"]["all"]["mae"]["dynamic"] == pytest.approx(.25)
    assert score["panels"]["historical"]["mae"]["constant"] == 1
    with pytest.raises(ValueError):
        panel_score(observed, {"dynamic": {"a": [1]}}, ["a"])
