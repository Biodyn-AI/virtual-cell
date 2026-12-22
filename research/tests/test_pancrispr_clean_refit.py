import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_clean_refit import censored_csv


def test_withheld_rows_are_never_numerically_decoded_and_donor_means_are_finite(tmp_path):
    p=tmp_path/'source.csv'
    p.write_text(',A (2),B (3),C (4)\nM1,1,2,3\nBAD,never,decode,this\nM2,,4,8\nM3,2,8,7\n')
    ids,values,seen=censored_csv(p,{'M1':'P1','M2':'P1','M3':'P2'},['3','2'])
    np.testing.assert_equal(ids,['P1','P2']);np.testing.assert_equal(values,[[3,1],[8,2]]);assert seen==['M1','M2','M3']
