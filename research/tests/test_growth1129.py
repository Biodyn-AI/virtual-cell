"""Small examples for dose alignment, outcome masking and symmetric growth transfer."""

import numpy as np
import pandas as pd
import pytest

from scripts import growth1129 as study


def rows(batch, sparse=False):
    for x in range(4):
        for y in range(4):
            if (not x and not y) or (sparse and x == y):
                continue
            yield ("cell", "first", "second", x, y, batch, 100 - 10 * x - 5 * y)


def test_same_batch_margins_and_sparse_mask():
    frame = pd.DataFrame([*rows("A"), *rows("B", True)], columns=study.COLUMNS)
    frame.loc[(frame.batch == "A") & (frame.x == 0) & (frame.y == 3), "batch"] = "C"
    panels = study.ddr_panels(frame)
    assert not panels["full"]
    assert len(panels["sparse"]) == 1
    grid, mask = panels["sparse"][0]
    assert np.array_equal(mask, ~np.eye(3, dtype=bool))
    np.testing.assert_array_equal(grid.response[:, 0], [100, 90, 80, 70])


def test_skip_outcomes_at_read_time(tmp_path):
    path = tmp_path / "example.tsv"
    path.write_text("line\tx\ty\tvalue\na\t1\t1\tSECRET\na\t1\t0\t50\na\t0\t1\t75\n")
    with path.open("rb") as f:
        readings = study.select_values(f, "value", np.array([False, True, True]))
    np.testing.assert_allclose(readings, [np.nan, 50, 75])


def test_aggregates_repeats_before_scoring():
    frame = pd.DataFrame(
        [*rows("A"), ("cell", "first", "second", 1, 1, "A", 95)], columns=study.COLUMNS
    )
    panel = study.ddr_panels(frame)["full"]
    grid, mask = panel[0]
    assert mask.all() and grid.response[1, 1] == 90
    frame.loc[(frame.x > 0) & (frame.y > 0), "value"] = np.nan
    blinded, blinded_mask = study.ddr_panels(frame)["full"][0]
    assert np.isnan(blinded.response[1:, 1:]).all()
    np.testing.assert_array_equal(blinded_mask, mask)


@pytest.mark.parametrize(
    ("r", "v"), [(0.25, [0, 25, 100, 130]), (0.5, [20, 50, 90, 110])]
)
def test_latent_growth_roundtrip(r, v):
    g = study.growth(np.array(v), r)
    assert g[1] == 0
    np.testing.assert_allclose(study.viability(g, r), v)


def test_inhibition_determined_by_margins_alone():
    frame = pd.DataFrame(rows("A"), columns=study.COLUMNS)
    frame["value"] = (100 - frame.value) / 100
    panels = study.ddr_panels(frame)["full"]
    grid, _ = panels[0]
    grid.response[1:, 1:] = 9999
    info = study.normalize(panels)
    assert info["multiplier"] == 100 and info["inhibition"]
    np.testing.assert_allclose(grid.response[0], [100, 95, 90, 85])


def test_exact_neighborhood_order_and_symmetric_signed_action():
    grid = study.shape.from_margins(
        [0, 1, 2, 4], [0, 2, 6, 8], [100, 95, 85, 50], [100, 80, 30, -10]
    )
    inputs = study.neighborhoods(grid, smooth=False)
    np.testing.assert_array_equal(inputs[0], [95, 95, 85, 80, 80, 30])
    np.testing.assert_array_equal(inputs[-1], [85, 50, 50, 30, -10, -10])
    np.testing.assert_allclose(study.signed_action(inputs)[[0, -1]], [76, -10])
    np.testing.assert_allclose(
        study.signed_action(inputs), study.signed_action(np.roll(inputs, 3, axis=1))
    )


def test_line_balance_and_baseline_reselection():
    costs = np.array([[1, 0, 6], [1, 0, 6], [2, 6, 0], [1, 2, 1]], dtype=float)
    lines = study.by_line(costs, ["a", "a", "b", "c"])
    np.testing.assert_array_equal(lines.mean(axis=0), [4 / 3, 8 / 3, 7 / 3])
    scores = study.stats(lines, ["ours", "first", "second"])
    assert scores["best"] == "second" and scores["omission_wins"] == 1


def test_exchangeable_calibration_features_and_single_agent_null():
    x = np.array(
        [
            [80.0, 50.0, 20.0, 99.0, 85.0, 78.0],
            [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            [80.0, 20.0, -10.0, 20.0, -15.0, -25.0],
        ]
    )
    features = study.calibration_features(x)
    np.testing.assert_allclose(
        features, study.calibration_features(np.roll(x, 3, axis=1))
    )
    np.testing.assert_allclose(features[1], 0)
    assert np.isfinite(features).all()


def test_reference_mixture_excludes_candidate():
    models = {
        "ours": np.array([5.0, 10.0]),
        "one": np.array([0.0, 0.0]),
        "two": np.array([7.0, 8.0]),
    }
    generated = dict(study.with_mixtures(models))
    assert set(generated) == {"ours", "one", "two", "one+two"}
    np.testing.assert_array_equal(generated["one+two"], [3.5, 4])


def test_scoring_weights_sparse_observations_only():
    frame = pd.DataFrame(rows("A", True), columns=study.COLUMNS)
    panel = study.ddr_panels(frame)["sparse"]
    grid, mask = panel[0]
    forecasts = grid.response[1:, 1:][mask].copy()
    np.testing.assert_allclose(study.grid_costs(panel, forecasts + 3), [3.0])
    with pytest.raises(ValueError):
        study.grid_costs(panel, forecasts[:-1])
