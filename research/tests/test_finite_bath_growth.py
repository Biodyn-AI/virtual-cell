from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_partial_medium_exchange_preserves_intracellular_states_and_dilutes_spent_medium():
    from simulate_finite_bath_growth import replace_medium
    before = np.array([4., 10., 7.])
    after = replace_medium(before, [0, 1], 1, 5., .8)
    assert np.allclose(after, [.8, 6, 7])
    assert np.array_equal(before, [4, 10, 7])
    with pytest.raises(ValueError):
        replace_medium(before, [0, 1], 2, 5., .8)


def test_egf_unit_conversion_and_intermediate_doses_have_their_own_coordinates():
    from simulate_finite_bath_growth import DOSES_PG
    assert DOSES_PG[0] == 0
    assert tuple(sorted(set(DOSES_PG))) == DOSES_PG
    assert {20, 200, 20000} <= set(DOSES_PG)
