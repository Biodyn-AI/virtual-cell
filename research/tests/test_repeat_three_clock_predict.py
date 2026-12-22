import numpy as np
import pytest
from repeat_three_clock_predict import forecast
from repeat_three_clock_growth import design, kinetic


def test_future_free_standalone_matches_the_trained_recipe_in_sparse_singletons_and_groups():
    raw = np.array([[0, 1, 1], [5, 18, 3], [7, 7, 9], [8, 11, 15], [0, 0, 0]], float)
    dates = ["a", "a", "a", "b", "z"]
    lines = ["L", "L", "Q", "L", "R"]
    rows = [
        {
            "group_id": str(i),
            "date": d,
            "line": l,
            **{"count" + str(h): v for h, v in zip((0, 12, 24), x)},
        }
        for i, (d, l, x) in enumerate(zip(dates, lines, raw))
    ]
    val = forecast(rows)
    observed = kinetic(design(raw, dates, lines), 0.24, 1, 0.5)
    np.testing.assert_allclose(
        [r["predicted_count36"] for r in val],
        np.maximum(0, (raw[:, -1] + 1) * np.exp2(observed) - 1),
        atol=1e-12,
    )
    with pytest.raises(ValueError):
        forecast(rows + [rows[0]])
    with pytest.raises(ValueError):
        forecast([{**rows[0], "count36": 12}])


def test_groupwise_leave_one_out_medians_cover_small_groups_ties_and_unsorted_input():
    from repeat_three_clock_predict import leave_one_out

    for series in (
        [4.0, 9.0],
        [8.0, 8.0, 8.0],
        [20.0, 0.0, 2.0],
        [10.0, 3.0, 5.0, 4.0],
        [1.0, 0.0, 0.0, 4.0, 8.0, 9.0],
    ):
        raw = np.array(series)
        np.testing.assert_array_equal(
            leave_one_out(raw), [np.median(np.delete(raw, j)) for j in range(len(raw))]
        )
    with pytest.raises(ValueError):
        leave_one_out([3.0])


def test_driver_remains_equal_to_historical_definition_across_many_realistic_clusters():
    rng = np.random.default_rng(42)
    raw = rng.negative_binomial(3, 0.2, (128, 3)).astype(float)
    dates = rng.choice(list("abcdef"), len(raw))
    lines = rng.choice(list("ABCDE"), len(raw))
    dates[-1], lines[-1] = "z", "Z"
    rows = [
        {
            "group_id": str(i),
            "date": d,
            "line": l,
            **{"count" + str(h): v for h, v in zip((0, 12, 24), x)},
        }
        for i, (d, l, x) in enumerate(zip(dates, lines, raw))
    ]
    observed = kinetic(design(raw, dates, lines), 0.24, 1, 0.5)
    np.testing.assert_allclose(
        [r["predicted_count36"] for r in forecast(rows)],
        np.maximum(0, (raw[:, -1] + 1) * np.exp2(observed) - 1),
        atol=1e-12,
    )
