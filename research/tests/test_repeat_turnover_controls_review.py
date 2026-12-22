import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_controls_review import summarize


def test_equal_gene_group_and_other_dish_reference():
    groups = np.array(["A", "A", "B"])
    obs = np.array([[0.2, 0.4], [0.4, np.nan], [0.8, 0.4]])
    predictions = np.array([[0.3], [0.4], [0.8]])
    actual = summarize(groups, predictions, obs)
    assert np.isclose(actual["scores"][0], 0.1)
    assert actual["repeat"]["proteins"] == 2
    assert np.isclose(actual["repeat"]["mean_other_dishes"], 0.3)
    assert np.isclose(actual["repeat"]["models"][0], 0.15)
