from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from freeze_palbo_lincs_dose import registered_plates


def test_wrong_dose_or_reference_well_is_rejected():
    original={'LJP006_MCF10A_A':{'DMSO':['p:v'],'hours':24,'drug':{}}}
    common=dict(det_plate='LJP006_MCF10A_A',cell_id='MCF10A',pert_time='24',pert_time_unit='h')
    wells=[dict(common,inst_id='p:v',pert_iname='DMSO'),
           dict(common,inst_id='p:a',pert_iname='palbociclib',pert_type='trt_cp',pert_id='BRD-K51313569',pert_dose='1.11',pert_dose_unit='um')]
    assert registered_plates(wells,original,[1.11])['LJP006_MCF10A_A']['drug']=={'1.11':'p:a'}
    with pytest.raises(ValueError):
        registered_plates(wells,original,[.37])
    wells[0]['inst_id']='p:wrong'
    with pytest.raises(ValueError):
        registered_plates(wells,original,[1.11])
