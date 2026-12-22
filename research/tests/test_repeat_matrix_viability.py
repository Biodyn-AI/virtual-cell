import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability import encode, flip, surfaces, split


def raw_grid():
    a = np.array([120.0, 80.0, 40.0])
    b = np.array([95.0, 60.0, -10.0])
    return np.r_[np.delete(np.outer(a, b).ravel() / 100, 4), a, b, [1, 2, 4, 3, 9, 15]]


def test_native_bliss_and_orientation():
    x = encode(raw_grid()[None, :])
    np.testing.assert_array_equal(flip(flip(x)), x)
    np.testing.assert_allclose(x[0, 8:10], [0.5, round(np.log(3) / np.log(5), 6)])
    for orientation in (x, flip(x)):
        for name in ("expected", "interaction_coons"):
            assert surfaces(orientation)[name].item() == pytest.approx(48.0)


def test_refuse_exposed_target_or_pair():
    raw = raw_grid()
    frame = dict(
        x=np.tile(raw, (2, 1)),
        anchor=np.array([True, False]),
        y=np.array([33.0, np.nan]),
        ids=np.array(["a", "b"]),
        pair=np.array(["p", "q"]),
    )
    x, y, train, q, ids = split(frame)
    assert (len(x), len(q), list(train), list(ids)) == (1, 1, ["a"], ["b"])
    with pytest.raises(ValueError):
        split({**frame, "pair": np.array(["p", "p"])})
    with pytest.raises(ValueError):
        split({**frame, "y": np.array([33.0, 0.0])})
    with pytest.raises(ValueError):
        encode(np.zeros((1, 20)))
