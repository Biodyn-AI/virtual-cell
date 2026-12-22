import math
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_myc_initiation_capacity import initiation_ceiling


def test_all_moieties_free_bound_respects_saturation_and_clearance():
    result=initiation_ceiling(3.,5.,2.,1.,1.6,1.)
    assert result['maximum_saturation_fold']==pytest.approx((5/7)/(3/5))
    assert result['residual_protein_factor']==pytest.approx(1.6/result['maximum_saturation_fold'])


@pytest.mark.parametrize('bad',[0.,-2.,math.inf,math.nan])
def test_invalid_vehicle_free_factor_is_rejected(bad):
    with pytest.raises(ValueError):
        initiation_ceiling(bad,5.,2.,1.,1.6,1.)
