from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_control_split_is_disjoint_balanced_within_mix_and_order_invariant():
    from cross_line_withdrawal import split_controls
    groups = {"b": ["B3", "B1", "B4", "B2"], "a": ["A2", "A1", "A3"]}
    first, second = split_controls(groups)
    assert first.isdisjoint(second) and first | second == set(groups["a"] + groups["b"])
    assert len(first & set(groups["b"])) == 2
    assert (first, second) == split_controls({k: list(reversed(v)) for k, v in reversed(list(groups.items()))})


def test_relaxation_surface_exactly_replays_scalar_model():
    from cross_line_withdrawal import curves
    from predict_tgfb_withdrawal import measured_response
    seed = np.array([-1.5, 0., 3.])
    tx = curves(seed, 2.)
    for i, day in enumerate((1/3, 1., 3.)):
        assert tx[i] == pytest.approx([measured_response(value, day, 2) for value in seed])
