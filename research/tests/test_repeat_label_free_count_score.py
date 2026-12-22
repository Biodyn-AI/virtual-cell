import numpy as np
import pytest
from repeat_label_free_count_score import evaluate


def test_exact_tie_prevents_superiority():
    n = np.array([5, 12, 18, 3.0, 22, 6])
    forecasts = np.array([n, n, n + 5])
    out = evaluate(
        ["mine", "twin", "other"],
        forecasts,
        n,
        ["a", "a", "b", "b", "c", "c"],
        "mine",
        draws=20,
    )
    assert out["adjusted_lower_margin"] == 0 and not out["superior"]
    assert out["exact_ordered_draws"] == 27
    assert out["identical"] == ["twin"] and out["point_rank"] == 1


def test_competitor_is_reselected_with_same_physical_draws():
    actual = np.array([0.0, 0.0, 0.0])
    count = np.array([[1.0, 1.0, 1.0], [0, 2, 2], [5, 0, 0]])
    out = evaluate(
        ["mine", "r1", "r2"], count, actual, ["a", "b", "c"], "mine", draws=20
    )
    assert out["margin_distribution"]["minimum"] == -1
    assert set(out["competitor_wins_by_draw"]) == {"r1", "r2"}
    with pytest.raises(ValueError):
        evaluate(["same", "same"], count[:2], actual, ["a", "b", "c"], "same", draws=10)
