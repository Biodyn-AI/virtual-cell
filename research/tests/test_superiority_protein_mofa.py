from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_protein_mofa import conditional_factors


def test_inductive_factor_posterior_uses_only_observed_features_and_loading_uncertainty():
    x=np.array([[3.,np.nan],[3.,5.]])
    w=np.array([[2.],[1.]])
    e2=w*w+1
    got=conditional_factors(x,w,e2,np.array([2.,1.]))
    np.testing.assert_allclose(got[:,0],[12/11,17/13])
