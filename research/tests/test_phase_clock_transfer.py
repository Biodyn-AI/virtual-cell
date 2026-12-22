from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_prefix_contains_only_completed_transitions():
    from phase_clock_transfer import prefix
    cells = np.array([[5, 8, 6], [8, 10, 8], [18, 1, 4], [3, 2, 3]], dtype=float)
    earlier = prefix(cells, 12)
    np.testing.assert_array_equal(earlier, [[5, -1, -1], [8, -1, -1], [-1, -1, -1], [3, 5, 8]])
    cells[:3, 2] += 101
    np.testing.assert_array_equal(earlier, prefix(cells, 12))


def test_conditional_clock_preserves_survival_and_remaining_units():
    from phase_clock_transfer import empirical_remaining
    donor = np.array([[3, 4, 5], [3, 4, 5], [3, 4, 5]], dtype=float)
    rng = np.random.default_rng(17)
    np.testing.assert_allclose(empirical_remaining(donor, 1, 2, rng), 7.)
    with pytest.raises(ValueError):
        empirical_remaining(donor, 1, -1, rng)
