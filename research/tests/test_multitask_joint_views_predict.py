import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from multitask_joint_views_predict import compile_bases, predict_base
from multitask_protein import base_forecasts


def test_compiled_protein_kernels_and_neighbors_match_study():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(42,7));y=rng.normal(size=(42,9));y[2,4]=np.nan
    q=rng.normal(size=(4,7));t=np.repeat('t',len(x));tq=np.repeat('t',len(q))
    expected=base_forecasts(x,y,t,q,tq)
    members=['ridge_a4','gaussian_2_a1','neighbors_3']
    w=compile_bases(x,y,members,'protein')
    for member in members:
        np.testing.assert_allclose(predict_base(w,q,member,'protein'),expected[member],atol=2e-6)


def test_compile_drug_logit_and_neighbors_are_bounded_on_valid_auc():
    rng=np.random.default_rng(90)
    x=rng.normal(size=(30,7));y=rng.uniform(size=(30,9));y[2,4]=np.nan
    q=rng.normal(size=(3,7));members=['knn_7','logit_96']
    w=compile_bases(x,y,members,'drug')
    for n in members:
        z=predict_base(w,q,n,'drug')
        assert z.shape==(3,9) and np.all((z>=0)&(z<=1))
