from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_tabicl_direct import direct_shapes


def test_blocked_queries_align_all_features_and_never_ingest_held_bodies():
    rng = np.random.default_rng(42)
    n = 21
    z = {"ids": np.array([str(i) for i in range(n)]), "anchor": np.arange(n) < 10}
    for s in (2, 8):
        z[f"profile{s}"] = rng.normal(size=(1, n, 16))
        z[f"coords{s}"] = rng.normal(size=(1, n, 2))
    z["profile2"][:, 10:] = np.nan
    z["nuclei2"] = rng.normal(size=(1, n, 8))

    def fake(x, y, t, *args, **kwargs):
        assert len(y) == 10 and np.isfinite(y).all()
        return {k: np.full(len(t), y.mean()) for k in ("mean", "median")}

    out = direct_shapes(z, 8, 2, None, "cpu", predict=fake)
    assert out["values2"].shape == (11, 2, 8)
    np.testing.assert_array_equal(out["ids2"], z["ids"][10:])
    z["profile2"][0, -1, 0] = 1
    try:
        direct_shapes(z, 8, 2, None, "cpu", predict=fake)
    except ValueError:
        return
    raise AssertionError("Accepted a held cell-body feature")
