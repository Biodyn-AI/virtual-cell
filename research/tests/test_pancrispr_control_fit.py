import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_replicated_reference_patient_stays_in_one_fold_and_has_one_total_vote():
    from pancrispr_control_fit import control_folds
    patients=np.array([f'p{i}' for i in range(13)]+['p1','p1'])
    folds,weights=control_folds(patients)
    assert len(set(folds))==5
    for p in set(patients):
        assert len(set(folds[patients==p]))==1
        np.testing.assert_allclose(weights[patients==p].sum(),1)
