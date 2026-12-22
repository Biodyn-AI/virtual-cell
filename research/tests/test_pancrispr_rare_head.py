import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from predict_pancrispr_rare import probability_below,aligned_query
from pancrispr_rare_head import loo_predictions


def test_conditional_empirical_tail_matches_direct_finite_counts():
    observed=np.array([[-2.,-1.,np.inf],[-1.,0.,1.],[0.,.5,2.]])
    cutoff=np.array([[-1.,.1,-.2],[0.,1.,2.]])
    expected=np.array([[(np.sum(row<q)+.5)/(np.isfinite(row).sum()+1) for row,q in zip(observed,query)] for query in cutoff])
    np.testing.assert_array_equal(probability_below(observed,np.isfinite(observed).sum(1),cutoff),expected)


def test_analytic_leave_one_out_ridge_matches_actual_refits():
    rng=np.random.default_rng(42);x=rng.normal(size=(13,4));y=rng.normal(size=(13,5))
    expected=[]
    for i in range(len(x)):
        ix=np.arange(len(x))!=i
        h=x[ix];target=y[ix];xc=h-h.mean(0)
        beta=np.linalg.solve(xc.T@xc+4*np.eye(x.shape[1]),xc.T@(target-target.mean(0)))
        expected.append(target.mean(0)+(x[i]-h.mean(0))@beta)
    _,_,held=loo_predictions(x,y,4)
    np.testing.assert_allclose(held,expected,rtol=0,atol=1e-12)


def test_query_reordering_and_missing_landmarks_use_training_median():
    raw=np.array([[2.,np.nan,1.]])
    expected=np.array([[1.,2.,3.]])
    np.testing.assert_array_equal(aligned_query(['b','c','a'],raw,['a','b','c'],[1,2,3],.6),expected)


def test_probability_scoring_uses_only_observed_data_and_equal_donor_weights():
    from pancrispr_rare_score import probability_metrics
    forecast=np.array([[.25,.25,np.nan],[.75,.75,.75]])
    outcomes=np.array([[-1.,0.,np.nan],[-1.,-1.,-1.]])
    m=probability_metrics(forecast,outcomes)
    np.testing.assert_allclose(m['brier'],(.3125+.0625)/2)
    np.testing.assert_allclose(m['measured_risk'],.75)
    np.testing.assert_allclose(m['predicted_risk'],.50)
