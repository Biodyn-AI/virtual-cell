from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_alignment_nuclear import block_calibration


def test_block_solver_matches_joint_ridge_and_unseen_plate_returns_shared_model():
    rng = np.random.default_rng(152)
    x = rng.normal(size=(90, 5))
    loc = rng.normal(size=(90, 3))
    g = np.repeat([0, 1, 2], 30)
    y = rng.normal(size=(90, 4))
    t = rng.normal(size=(16, 5))
    lt = rng.normal(size=(16, 3))
    gt = np.repeat([1, 3], 8)
    q = block_calibration(x, loc, g, y, t, lt, gt, 2.0, 4.0, False)

    def full(a, b, groups):
        return np.c_[
            np.ones(len(a)),
            a,
            *[np.c_[np.ones(len(a)), b] * (groups == k)[:, None] for k in (0, 1, 2)],
        ]

    z = full(x, loc, g)
    zz = full(t, lt, gt)
    pen = np.diag(np.r_[0, np.repeat(2.0, 5), np.repeat(4.0, 12)])
    wanted = zz @ np.linalg.solve(z.T @ z + pen, z.T @ y)
    np.testing.assert_allclose(q, wanted, rtol=1e-8, atol=1e-8)
