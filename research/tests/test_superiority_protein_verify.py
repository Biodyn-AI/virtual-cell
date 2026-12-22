from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_protein_verify import matrix_loss, source_proteins


def test_mae_gives_each_cell_equal_weight_despite_missing_proteins():
    truth=np.array([[0.,np.nan],[0.,0.]])
    prediction=np.array([[6.,55.],[2.,4.]])
    assert matrix_loss(prediction,truth,np.array([2.,4.]))==2


def test_accessions_must_be_single_and_unique_and_requested_donors_in_order():
    annotations=pd.DataFrame({'ID':[100,101,102,103,104], 'Majority protein IDs':['A','B','B','C;D','E']})
    intensities=pd.DataFrame({'ID':[100,101,102,103,104],'c1':[1,2,3,4,5],'c2':[6,7,8,9,10]})
    proteins=source_proteins(annotations,intensities,['c2','c1'],['E','A','B','C'])
    np.testing.assert_equal(proteins,[[10,6,np.nan,np.nan],[5,1,np.nan,np.nan]])
