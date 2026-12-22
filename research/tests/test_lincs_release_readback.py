from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from extract_lincs_release_wells import chunk_values, registered_positions, confirm_conditions


def test_release_chunk_coordinates_have_independent_local_offsets():
    matrix=np.arange(36,dtype=np.float32).reshape(6,6)
    got=chunk_values(matrix,{'first':1,'middle':3,'last':5},{'101':1,'102':4},(2,3))
    assert got=={'101':{'first':7.,'middle':19.,'last':31.},
                 '102':{'first':10.,'middle':22.,'last':34.}}
    ids=np.asarray([b'X',b'B',b'A',b'D',b'Y'])
    assert registered_positions(ids,{'A','B','Y'},block=2)=={'A':2,'B':1,'Y':4}
    with pytest.raises(ValueError,match='Duplicate'):
        registered_positions(np.asarray([b'A',b'B',b'A']),{'A'},block=1)


def test_release_requires_cell_drug_and_physical_position_to_agree():
    meta={'sample_id':'P:A01','det_plate':'P','det_well':'A01','cell_iname':'MCF10A',
          'pert_type':'trt_cp','cmap_name':'gefitinib','pert_id':'BRD-K64052750','pert_dose_unit':'uM',
          'pert_dose':'0.37','pert_time':'24','pert_time_unit':'h'}
    confirm_conditions({'P':{'hours':24,'drug':{'0.37':'P:A01'},'DMSO':[]}}, {'P:A01':meta})
    for k,value in [('det_well','A02'),('pert_id','other'),('pert_dose','0.9'),('cell_iname','MCF7')]:
        with pytest.raises(ValueError):
            confirm_conditions({'P':{'hours':24,'drug':{'0.37':'P:A01'},'DMSO':[]}}, {'P:A01':dict(meta,**{k:value})})
