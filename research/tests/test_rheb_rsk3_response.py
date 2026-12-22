from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_every_replicate_absolute_error_bound_is_direction_specific():
    from audit_rheb_rsk3_observations import robust_interval
    assert robust_interval([.1,.3])==pytest.approx([0,.2])
    assert robust_interval([-.8,-.3])==pytest.approx([-.6,0])
    assert robust_interval([-.1,.2]) is None
    assert robust_interval([0.,.2]) is None
    assert robust_interval([]) is None


def test_rheb_and_rsk3_enrollment_selects_distinct_native_delayed_gains():
    from fit_rheb_rsk3_response import gene_gain
    assert gene_gain('RHEB')=='flat_response_gain_RHEB'
    assert gene_gain('RPS6KA2')=='flat_response_gain_RPS6KA2'
    with pytest.raises(ValueError):
        gene_gain('RPS6KA3')


def test_plate_contrasts_use_own_vehicle_then_weight_plates_equally():
    from score_rheb_ljp005 import plate_measurements
    wells={'a':('A',3,'DMSO',0.),'b':('A',3,'DMSO',0.),'c':('A',3,'PD-184352',1.),
           'd':('B',3,'DMSO',0.),'e':('B',3,'PD-184352',1.)}
    obs=plate_measurements(wells,{'a':1.,'b':3.,'c':4.,'d':10.,'e':11.})
    assert obs['PD-184352']['3:1.0']['observed']==1.5
    assert obs['PD-184352']['3:1.0']['plates']=={'A':2.,'B':1.}
