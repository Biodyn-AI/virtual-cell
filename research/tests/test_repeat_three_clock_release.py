import numpy as np
import pytest
from repeat_three_clock_release import compare, assemble


def test_date_draw_reselects_the_best_rival_in_each_bootstrap():
    # The point winner loses to a different competitor on the second physical day.
    names = ["project/selected", "first", "second"]
    forecasts = np.array([[1.0, 1.0], [0.0, 3.0], [3.0, 0.0]])
    out = compare(names, forecasts, np.zeros(2), np.array(["A", "B"]), set())
    assert out["ordered_draws"] == 4 and out["best_rival_mae"] == 1.5
    assert out["point_margin"] == 0.5 and out["adjusted_lower"] == -1
    assert not out["adjusted_success"]


def test_numeric_join_requires_exact_rows_and_all_competitors(tmp_path):
    np.savez(tmp_path / "p.npz", ids=["b", "a"], names=["f"], values=[[1.0], [2.0]])
    names, values = assemble([tmp_path / "p.npz"], ["a", "b"])
    assert names == ["f"] and values.tolist() == [[2.0, 1.0]]
    with pytest.raises(ValueError):
        assemble([tmp_path / "p.npz"], ["a", "c"])
