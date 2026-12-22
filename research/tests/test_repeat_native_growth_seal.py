import numpy as np
from repeat_native_growth_seal import date_margins, score_panel


def test_reselection_is_done_separately_on_each_physical_draw():
    # Nominee is worse on one date and better on the other. The rival changes by date.
    losses = np.array([[1, 0, 3], [1, 3, 0]], dtype=float)
    draws = date_margins(losses, np.array(["a", "b"]), 0)
    assert sorted(draws.tolist()) == [-1, -1, 0.5, 0.5]


def test_an_exact_equal_competitor_prevents_claim():
    y = np.array([4.0, 6, 8])
    values = np.column_stack((y, y, y + 1))
    panel = score_panel(
        y, values, ["ours", "same", "other"], np.array(["d1", "d2", "d2"]), "ours"
    )
    assert panel["all_others"]["adjusted_lower"] == 0
    assert panel["success"] is False
