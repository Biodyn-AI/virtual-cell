from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_protein_shi import measured


def test_linear_scale_uses_only_calibration_cells_and_aggregates_identical_donor_replicates():
    m=pd.DataFrame({'Protein Uniprot ID':['P1','P2','P2','P3'],'C_1':[2048,20,20,1024],'C_2':[4096,22,22,2048],'N_1':[1,1,1,0.]})
    y,left,right,linear,removed=measured(m,['C','N'],np.array([True,False]),['P1','P2','P3'])
    assert linear and removed==0
    np.testing.assert_equal(y,[[11.5,np.nan,10.5],[0.,np.nan,np.nan]])
    assert left[0,0]==11 and right[0,0]==12
