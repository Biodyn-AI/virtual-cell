import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_tgfb_smad_rna import exponential_response, fit_production, donor_indices


def test_first_order_response_has_native_half_life_and_exact_ramp():
    assert np.allclose(exponential_response([1., 1., 1.], 10, 10), [0., .5, .75])
    assert np.isclose(exponential_response([0., 1.], 10, 10)[1], 1 - .5 / math.log(2))
    with pytest.raises(ValueError):
        exponential_response([0., 1.], 0, 10)


def test_fit_recovers_single_shared_production_change_with_bounds():
    response = np.array([[.1, .3], [.5, .9]])
    assert np.isclose(fit_production(response, np.log2(1 + .45 * response)), .45)
    assert fit_production(response, np.zeros_like(response)) == 0
    assert fit_production(response, np.full_like(response, -10)) == -.95


def test_repeated_zero_time_references_are_paired_by_replicate():
    header = ['gene', 'rpkm_ctrl_0000_R1', 'rpkm_low_0045_R1',
              'rpkm_ctrl_0000_R2', 'rpkm_low_0045_R2',
              'rpkm_ctrl_0000_R1', 'rpkm_high_0045_R1']
    assert donor_indices(header)['high', 45, 1] == (5, 6)
    with pytest.raises(ValueError):
        donor_indices(['gene', 'rpkm_ctrl_0000_R2', 'rpkm_low_0045_R1'])
