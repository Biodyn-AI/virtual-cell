from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from chahrour_guide_source import sparse_pack, recover


def test_bitwise_restore_and_exactly_one_positive_finite_guide():
    x=np.array([[0.,15.,0.],[-0.,0.,1.],[2.,0.,3.],[0.,0.,0.],[5.,np.nan,0.]],dtype='<f8')
    position,value=sparse_pack(x.tobytes())
    restored,cols,umis=recover(position,value,5,3)
    assert restored.tobytes()==x.tobytes()
    assert cols.tolist()==[1,2,-1,-1,-1]
    assert umis.tolist()==[15,1,0,0,0]
