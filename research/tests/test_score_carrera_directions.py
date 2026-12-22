import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_carrera_directions import direction_counts


def test_material_response_disagreements_and_neutral_forecasts():
    counts=direction_counts([.10,-.10,.03,.2,-.2,.01],[.10,.10,.5,0,-.11,-.02],.10)
    assert counts==dict(n=6,measured_material=4,correct_material=2,opposite_material=1,
                        missed_by_near_flat_forecast=1,forecast_material_on_near_flat_measurement=1,both_near_flat=1)


def test_direction_counts_reject_incomplete_or_misaligned_contrasts():
    for a,b in [([float('nan')],[0]),([0],[0,.1])]:
        with pytest.raises(ValueError):
            direction_counts(a,b,.05)
