from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from forecast_flat_rna_scenarios import protocol_scenarios, scenario_rows


def test_protocols_preserve_wolfer_clock_and_ambiguous_series_grid():
    labels = protocol_scenarios()
    assert {hours for hours, dose in labels if 'GSE14987' in labels[hours,dose]} == {0,6,12,18,24}
    assert {dose for hours, dose in labels if 'GSE14987' in labels[hours,dose]} == {50}
    assert len([v for v in labels.values() if 'GSE33538' in v]) == 12


def test_moving_pbs_reference_is_distinct_from_own_time_zero():
    treated = np.array([[2.,3.,4.,6.]])
    control = np.array([[2.,2.,4.,3.]])
    row = scenario_rows(['AKT2'],treated,control)['AKT2']
    assert row['own_t0'] == [1.,1.5,2.,3.]
    assert row['matched_pbs'] == [1.,1.5,1.,2.]
    with pytest.raises(ValueError):
        scenario_rows(['AKT2'],treated,control*0.)
