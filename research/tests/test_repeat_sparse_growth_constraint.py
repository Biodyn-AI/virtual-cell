import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_constraint import minimum_future


def test_single_population_achieves_bound_and_two_populations_exceed_it():
    rates = np.array([0.6, 1.7])
    by_day = np.array([np.sum([15.0, 40.0] * rates**d) for d in range(3)])
    assert minimum_future(8, 12) == 18
    assert minimum_future(*by_day[:2]) < by_day[2]
    with pytest.raises(ValueError):
        minimum_future(0, 10)
