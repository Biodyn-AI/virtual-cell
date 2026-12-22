import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_direct_and_crossed_envelopes_use_the_named_physical_reference():
    from repeat_turnover_colorado_zero_reference import observed_old

    # q=1 - (1 - timed/zero)/(1-0.94^sites).
    zero = np.array([0.50, 0.65])
    q = np.array([0.8, 0.7])
    sites = np.array([3.0, 4.0])
    timed = zero * (1 - (1 - q) * (1 - 0.94**sites))
    assert np.allclose(observed_old(timed, zero, sites), q)
    assert not np.allclose(observed_old(timed, zero[::-1], sites), q)
    with pytest.raises(ValueError):
        observed_old(timed, np.array([0.0, 0.65]), sites)
