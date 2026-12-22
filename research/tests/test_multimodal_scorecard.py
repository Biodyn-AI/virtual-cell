from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_selected_scores_keep_units_and_flag_invalid_saved_errors():
    from multimodal_scorecard import comparison
    row = comparison("protein", "AKT", "crossed axes", "normalized fluorescence",
                     {"native": .5, "separable": .1}, ("native", "separable"), "assay.json")
    assert row["scores"] == {"native": .5, "separable": .1}
    assert row["better"] == "lower"
    assert row["units"] == "normalized fluorescence"
    with pytest.raises(ValueError):
        comparison("RNA", "test", "known start", "log2", {"model": float("nan")}, ("model",), "x.json")


def test_fitness_metrics_keep_ranking_direction_and_allow_negative_mcc():
    from multimodal_scorecard import comparison
    row = comparison("Genetic fitness", "depletion", "external screen", "dimensionless", {"constant": 0., "model": -.2},
                     ("constant", "model"), "screen.json", metric="MCC")
    assert row["better"] == "higher"
    assert row["scores"]["model"] == -.2
    with pytest.raises(ValueError):
        comparison("Genetic fitness", "depletion", "screen", "dimensionless", {"model": 1.1},
                   ("model",), "screen.json", metric="average_precision")
