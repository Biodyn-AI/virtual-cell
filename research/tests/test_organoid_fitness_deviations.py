from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_fitness_deviations import patient_center, simplex_weights

def test_patient_averaging_precedes_centering_and_ignores_fold_offset():
    x=np.array([[4.,9.],[2.,7.],[5.,5.]])
    ids=np.array(['a','a','b'])
    np.testing.assert_allclose(patient_center(x,ids),[[-1,1.5],[1,-1.5]])
    np.testing.assert_allclose(patient_center(x+[3,-50],ids),patient_center(x,ids))

def test_simplex_reconstructs_known_nonnegative_mixture():
    x=np.array([[0,1,1],[0,2,-1],[0,-1,2.],[0,1,-1.]])
    w=np.array([.2,.3,.5])
    fit=simplex_weights(x.T@x,x.T@(x@w))
    np.testing.assert_allclose(fit,w,atol=.00002)
