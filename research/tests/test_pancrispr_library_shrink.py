import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from pancrispr_library_shrink import choose_alpha,linear_source,source_at


def test_choose_alpha_uses_patient_weights_and_prefers_sharing_on_ties():
    mae=np.array([[3.,2.,1.],[2.,2.,2.],[1.,2.,3.],[1.,2.,3.]])
    levels=np.array(['A','B','B','B']);votes=np.array([1.,1.,.5,.5])
    assert choose_alpha(mae,levels,votes)=={'A':1.,'B':0.}


def test_fold_safe_historical_source_matches_direct_ridge_after_input_shift():
    rng=np.random.default_rng(42);x=rng.normal(size=(22,8));y=rng.normal(size=(22,17));pilot=rng.normal(size=(3,8))
    model=linear_source(x,y);out=source_at(model,pilot)
    z=np.clip((x-x.mean(0))/x.std(0),-6,6);q=np.clip((pilot-x.mean(0))/x.std(0),-6,6)
    expected=y.mean(0)+q@np.linalg.solve(z.T@z+100*np.eye(8),z.T@(y-y.mean(0)))
    np.testing.assert_allclose(out[0],expected,atol=2e-6)
