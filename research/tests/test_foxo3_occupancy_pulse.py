from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_foxo3_occupancy_pulse import pulse_stock


def test_flat_input_preserves_mature_pool_and_relaxation_after_60_changes_only_late_output():
    assert pulse_stock([0.,0.,0.],100.,'persist')==pytest.approx([0.,0.,0.,0.])
    persistent=pulse_stock([0.,-1.,-.3],100.,'persist')
    recovering=pulse_stock([0.,-1.,-.3],100.,'recover_by_90')
    assert persistent[:2]==pytest.approx(recovering[:2])
    assert 0>recovering[-1]>persistent[-1]
    assert np.isfinite(persistent).all()
