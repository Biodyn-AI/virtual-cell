from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_tissue_response import tissue_weight, reference

def test_tissue_sampler_preserves_patient_and_tissue_weighting():
    t=np.array(['a','a','a','a','b','b','b'])
    ids=np.array(['x','x','y','z','l','m','n'])
    first=np.array([[0,1],[0,1],[0,1],[0,1],[1,1],[1,1],[1,1]],float)
    other=first[::-1].copy()+3
    truth=.25*other+.75*first
    w=tissue_weight(first,other,truth,t,ids)
    np.testing.assert_allclose(w,.25,atol=1e-8)
    np.testing.assert_allclose(tissue_weight(first,other,truth+7,t,ids),.25,atol=1e-8)

def test_unknown_tissue_uses_global_reference():
    train=np.array([[0.,2.],[2.,4.],[4.,6.]])
    got=reference(train,np.array(['X','X','Y']),np.array(['X','New']),np.mean)
    np.testing.assert_allclose(got,[[1.,3.],[2.,4.]])
