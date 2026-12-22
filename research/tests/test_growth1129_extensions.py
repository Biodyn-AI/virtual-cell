"""Assignment and residual pooling tests on artificial names and values."""

import numpy as np
import pandas as pd
import pytest

from scripts import growth1129_extensions as ext


def test_strip_preserves_all_margin_information_and_rejects_mismatches():
    coords = (
        [(v, 0) for v in range(1, 6)]
        + [(0, v) for v in range(1, 7)]
        + [(v, 3) for v in range(1, 6)]
    )
    frame = pd.DataFrame(
        [("cell", "a", "b", x, y, "A", 100 - 2 * x - y) for x, y in coords],
        columns=ext.base.COLUMNS,
    )
    panel, _ = ext.strips(frame)
    grid, mask = panel[0]
    assert grid.response.shape == (6, 7)
    assert mask.sum() == 5 and mask[:, 2].all()
    np.testing.assert_array_equal(grid.response[0, 1:], [99, 98, 97, 96, 95, 94])
    assert np.isnan(grid.response[1:, 1:][~mask]).all()
    frame.loc[(frame.x == 0) & (frame.y == 3), "y"] = 7
    assert not ext.strips(frame)[0]


def test_diagonal_orientations_and_unobserved_pairs():
    frame = pd.DataFrame(
        {
            "name": ["a", "b", "b-a"],
            "dose": ["3|2|1", "1|2|3", "2-2|1-1|3-3"],
            "values": ["64|90|98", "95|78|42", "52|88|10"],
        }
    )
    panel, _ = ext.diagonal(frame, "line", set())
    grid, mask = panel[0]
    assert np.array_equal(mask, np.eye(3, dtype=bool))
    np.testing.assert_array_equal(grid.response[1:, 1:][mask], [88, 52, 10])
    assert not ext.diagonal(frame, "line", {("a", "b")})[0]
    frame.loc[2, "dose"] = "2-1|1-1|3-3"
    with pytest.raises(ValueError):
        ext.diagonal(frame, "line", set())


def test_indicators_are_exchangeable_and_unknown_effects_shrink():
    keys = [("l", "a", "b"), ("l", "b", "a"), ("m", "x", "y")]
    matrix = ext.indicators(keys)
    np.testing.assert_array_equal(matrix[0].toarray(), matrix[1].toarray())
    assert matrix[0].multiply(matrix[2]).sum() == 1


def test_reversed_pairs_excluded():
    ids = [("line", "a", "b", "batch"), ("line", "c", "d", "batch")]
    assert ext.disjoint(ids, [("b", "a")]) == ids[1:]
