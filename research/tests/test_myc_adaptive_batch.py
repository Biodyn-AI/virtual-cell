from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_myc_adaptive_batch import batch_plates


def test_missing_low_dose_wells_are_retained_and_duplicate_treatment_is_rejected():
    base=dict(det_plate='LJP005_MCF10A_3H_A',cell_id='MCF10A',pert_time='3',pert_time_unit='h')
    rows=[dict(base,inst_id=base['det_plate']+':A01',pert_iname='DMSO',pert_type='ctl_vehicle'),
          dict(base,inst_id=base['det_plate']+':A02',pert_iname='trametinib',pert_id='BRD-K12343256',pert_type='trt_cp',pert_dose='1.11',pert_dose_unit='um')]
    mapping=batch_plates(rows,{'trametinib':'BRD-K12343256'})
    assert mapping['trametinib'][base['det_plate']]['drug']=={'1.11':base['det_plate']+':A02'}
    with pytest.raises(ValueError):
        batch_plates(rows+[rows[-1]],{'trametinib':'BRD-K12343256'})
