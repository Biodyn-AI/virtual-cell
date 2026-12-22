import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_replay import audit_table


def test_keyed_patient_level_replay_reproduces_known_errors():
    y=np.array([[-2.,0,1.],[4.,5.,np.nan]])
    forecast=np.array([[[-1.,0.,1.],[3.,5.,8.]],[[0.,0.,0.],[0.,0.,0.]]])
    out=audit_table(y,forecast)
    np.testing.assert_allclose(out,[[1/3,1/2],[1,4.5]])


def test_patient_permutation_preserves_singleton_tissues_and_can_detect_alignment():
    from fresh_organoid_sanger_replay import patient_alignment
    y=np.array([[-2.,0.],[8.,15.],[50.,60.]])
    aligned=patient_alignment(y,y,np.array(['brain','brain','skin']),samples=999)
    assert aligned['exchangeable_patients']==2
    assert aligned['gain_over_shuffled']>3
    assert .40<aligned['p_one_sided']<.60
    invariant=patient_alignment(y,np.zeros_like(y),np.array(['brain','brain','skin']),samples=99)
    assert invariant['gain_over_shuffled']==0 and invariant['p_one_sided']==1
