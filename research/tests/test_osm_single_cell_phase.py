from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_osm_single_cell_phase import quality_mask, standardized


def test_author_strict_qc_thresholds():
    features=np.array([2000,2001,7499,7500,4000])
    assert quality_mask(features,np.full(5,100),np.array([0,7,0,0,8])).tolist()==[False,True,True,False,False]


def test_phase_standardization_removes_only_composition():
    # Each gene has the same within-phase expression in both treatments.
    counts=np.array([[[10,90],[90,10]],[[90,10],[10,90]]])
    totals=np.array([[100,300],[900,100/3]])
    values=standardized(counts[:1],totals,np.array([.25,.75]))
    assert np.allclose(values[0],0)
