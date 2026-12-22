import numpy as np
from repeat_rna_joint_rate import joint_anchor


def test_full_posterior_matches_linear_gaussian_normal_equations():
    c = np.array([[68, 32, 1, 1, 44, 56, 1, 1], [683, 317, 12, 8, 90, 110, 4, 6]])
    ext = np.array([0.5, -0.4])
    width = 0.12
    median = 0.3
    got = joint_anchor(c, ext, median, width, 0.5, True)
    for i, (l0, n0, _, __, l2, n2, *_) in enumerate(c):
        p0 = (l0 + 0.5) / (l0 + n0 + 1)
        p2 = (l2 + 0.5) / (l2 + n2 + 1)
        low0 = (1 - p0) / ((l0 + n0 + 1) * p0)
        low2 = (1 - p2) / ((l2 + n2 + 1) * p2)
        h = np.array([[1, 1], [1, 0], [0, 1.0]])
        w = np.diag([1 / low0, 1 / low2, 1 / width**2])
        y = np.array([np.log(p0), np.log(p2), median * np.exp(0.5 * ext[i])])
        state = np.linalg.solve(h.T @ w @ h, h.T @ w @ y)
        np.testing.assert_allclose(got[i], np.exp(state[0] - state[1]), atol=1e-12)
