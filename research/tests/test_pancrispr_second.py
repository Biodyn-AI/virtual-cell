import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_second import outcome_rows, identity_sets


def test_read_only_model_column_from_outcome_file(tmp_path):
    p=tmp_path/'scores.csv';p.write_text(',X,Y\nACH-123,1,2\nACH-456,3,4\n')
    assert outcome_rows(p)=={'ACH-123','ACH-456'}


def test_prior_donor_and_name_aliases_are_blocked():
    rows=[dict(ModelID='M1',PatientID='D1',CellLineName='Foo-2'),dict(ModelID='M2',PatientID='D2',CellLineName='T')]
    pats,aliases=identity_sets(rows,{'M1'});assert pats=={'D1'} and ('name','FOO2') in aliases and ('name','T') not in aliases


def test_exact_permutation_ignores_singleton_and_detects_matched_patient():
    import numpy as np
    from pancrispr_second_attribution import evaluate_assignment
    e=np.array([[0,1,1],[1,0,1],[1,1,0]],float)
    out=evaluate_assignment(e,['A','A','B']);assert out['patients']==2 and out['singletons']==1
    assert out['matched_error']==0 and out['expected_wrong_error']==1 and out['p_one_sided']==.5


def test_standardized_profile_removes_offset_and_positive_severity_scale():
    import numpy as np
    from pancrispr_second_attribution import error_matrices
    y=np.array([[-2.,-.3,0.,.6],[-2.,-.3,0.,.6]])
    p=np.vstack([y[0],.25*y[0]+2.]);raw,standardized=error_matrices(y,p)
    assert raw[0,1]>1;np.testing.assert_allclose(standardized,0,atol=1e-14)


def test_stored_float32_severity_has_tied_assignment_after_standardization():
    import numpy as np
    from pancrispr_second_attribution import error_matrices
    rng=np.random.default_rng(42)
    observed=rng.normal(size=(4,400));reference=rng.normal(size=400)
    forecasts=(reference[None,:]*np.array([.15,1.3,1.8,.7])[:,None]+.4).astype('f4')
    raw,normalized=error_matrices(observed,forecasts,affine_reference=reference)
    assert np.ptp(raw[0])>0.1
    np.testing.assert_array_equal(normalized,np.repeat(normalized[:,:1],len(observed),axis=1))


def test_independent_recount_handles_missing_recipient_targets_and_singletons():
    import numpy as np
    from pancrispr_second_replay import audit
    from pancrispr_second_attribution import error_matrices,evaluate_assignment
    observed=np.array([[-1,np.nan,1,2],[-2,1,-1.7,-.2],[1,9,3,7]],float)
    forecast=np.array([[-1,0,1.1,2.1],[-1.8,.9,-1.6,-.3],[1,9,3,7]],float)
    labels=['A','A','B']
    raw,normalized=error_matrices(observed,forecast)
    recounted=audit(observed.tolist(),forecast.tolist(),labels)
    for metric,errors in [('raw',raw),('standardized',normalized)]:
        expected=evaluate_assignment(errors,labels)
        assert recounted[metric]['patients']==2
        for key in ('matched_error','expected_wrong_error','gain'):
            np.testing.assert_allclose(recounted[metric][key],expected[key],atol=1e-14)
