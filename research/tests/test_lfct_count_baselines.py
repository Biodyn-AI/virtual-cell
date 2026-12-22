from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_ratio_uses_observed_hours_until_donor_ends():
    from lfct_count_baselines import trajectory_ratio

    t = np.arange(92) / 2.
    n = np.ones(92) * 100.
    n[60] = 122.
    n[91] = 150.
    r = trajectory_ratio(t, n)
    np.testing.assert_allclose(r, [1.22, 1., 1., 1.5 ** (24. / 21.5)])


def test_immigration_scales_with_receiving_count_at_origin():
    from lfct_count_baselines import projected_flows

    # Count always conserved apart from one new arrival each half hour.
    n = [100, 101, 102]
    for scale in (1., 3.):
        result = projected_flows(n, [0, 0], [0, 0], [1, 1], .5, 100., 100*scale)
        np.testing.assert_allclose(result, scale*np.array([112., 124., 136., 148.]))
