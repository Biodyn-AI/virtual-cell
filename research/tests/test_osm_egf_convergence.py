from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_osm_egf_convergence import shared_stock


def test_shared_promoter_takes_larger_same_direction_input_and_sums_opposed_inputs():
    times = [0, 60]
    assert np.allclose(shared_stock(60, times, [1, 1], [.5, .5], times), [1, 1.5])
    assert np.allclose(shared_stock(60, times, [-.9, -.9], [-.5, -.5], times), [1, .55])
    assert np.allclose(shared_stock(60, times, [1, 1], [-.5, -.5], times), [1, 1.25])


def test_internal_switch_is_integrated_at_its_exact_crossing():
    from forecast_osm_stat3_rna import response
    expected = 1 + response(60, [0, 30, 60], [1, .5, 1])
    assert np.allclose(shared_stock(60, [0, 60], [0, 1], [1, 0], [0, 60]), expected[[0, 2]])
