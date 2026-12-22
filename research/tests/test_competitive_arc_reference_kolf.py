from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_fast_discrimination_matches_reference_querywise():
    from competitive_arc_reference_kolf import ranks
    truth=np.array([[1.,0.,0.],[0.,3.,1.],[0.,0.,4.]])
    pred=truth[[1,2,0]]
    names=["x","y","z"];genes=["z","x","y"]
    actual=ranks(truth,pred,names,genes)
    expected=[]
    for i,t in enumerate(names):
        mask=np.array(genes)!=t
        distance=np.abs(truth[:,mask]-pred[i,mask]).sum(axis=1)
        expected.append(1-np.flatnonzero(np.argsort(distance)==i)[0]/3)
    np.testing.assert_equal(actual,expected)


def test_target_exclusion_and_missingness_in_donor_gene_regression():
    from competitive_arc_reference_kolf import calibrate
    x=np.array([[1.,2.],[2.,3.],[3.,4.],[4.,np.nan],[np.nan,1.]])
    y=np.array([[1000.,4.],[4.,6.],[6.,8.]])
    pred=calibrate(x,y,[0,1,2],["direct","b","c"],["direct","other"])
    assert np.isnan(pred[3,1]) and np.isnan(pred[4,0])
    np.testing.assert_allclose(pred[:4,0],[2,4,6,8],atol=1e-6)
    np.testing.assert_allclose(pred[:3,1],[4,6,8],atol=1e-6)


def test_external_complete_panel_and_own_target_ambiguity():
    from competitive_arc_reference_external import evaluate
    targets=["a","b","c"]; genes=["a","b","c","d","e"]
    observed=np.array([[1.,2,3,4,np.nan],[3.,4,2,1,4],[2.,1,4,3,5]])
    bank={"perfect":np.nan_to_num(observed),"zero":np.zeros(observed.shape)}
    out=evaluate(observed,targets,genes,bank)
    assert out["n_common_genes"]==4
    assert out["scores"]["perfect"]["mean_pds"]==1
    assert out["scores"]["perfect"]["top1"]==3


def test_amplitude_selection_requires_reference_retrieval_before_minimizing_error():
    from competitive_arc_reference_quantitative import choose
    candidates={"low_error":{"pds":.56,"mae":.01,"gain":1.},
                "reference":{"pds":.6,"mae":.04,"gain":1.},
                "eligible":{"pds":.61,"mae":.03,"gain":.5}}
    assert choose(candidates,"reference")=="eligible"


def test_signed_tails_preserve_both_signs_and_exclude_direct_target():
    from competitive_arc_reference_tail import signed_tail
    bank=np.array([[100.,.5,-.1,-3.,2.]])
    dense=signed_tail(bank,["self"],["self","a","b","c","d"],1.)
    sparse=signed_tail(bank,["self"],["self","a","b","c","d"],.25)
    np.testing.assert_array_equal(dense,[[0.,.5,-.1,-3.,2.]])
    np.testing.assert_array_equal(sparse,[[0.,0.,0.,-3.,2.]])


def test_smaller_error_counts_as_a_win():
    from competitive_arc_reference_quantitative import compare_errors
    summary=compare_errors({"a":.1,"b":.3},{"a":.2,"b":.3})
    assert summary["wins"]==1 and summary["ties"]==1
    assert summary["mean_difference"]<0


def test_portable_rank_fallback_and_nonnegative_rendering():
    from competitive_arc_reference_predict import predict
    model={"genes":np.array(["a","b"]),"sources":np.array(["nour","peer"]),
           "weight":.5,"gain":16.,"radius":np.array([1.,1.]),"center":np.array([0.,0.]),"control":np.array([.2,1.])}
    for key in ("nour","peer"):
        model[key+"_mu"]=np.zeros(2)
        model[key+"_scale"]=np.ones(2)
        model[key+"_known"]=np.ones(2,dtype=bool)
    input_profiles={"nour":np.array([[np.nan,-1.]]),"peer":np.array([[2.,np.nan]])}
    output=predict(model,input_profiles,["a"])
    assert output["delta"][0,0]==0
    np.testing.assert_allclose(output["delta"][0,1],16*np.tanh(-1))
    np.testing.assert_allclose(output["nonnegative_mean"],[[.2,0.]])
