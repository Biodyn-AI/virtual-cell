import io

import numpy as np
import pytest
from scipy.io import savemat

from repeat_p21_cdk2_rank122_sources import selected_mat_values, split


@pytest.mark.parametrize('compression',[True,False])
def test_select_only_declared_protein_indices(compression):
    source=io.BytesIO()
    savemat(source,dict(cdk2incIF=np.array([[7.,float('nan'),11.]]), unrelated=np.array([9.,2.])),
            do_compression=compression)
    observed=selected_mat_values(source.getvalue(),{'cdk2incIF':[2,0]})
    np.testing.assert_array_equal(observed['cdk2incIF'],[11.,7.])
    with pytest.raises(ValueError):
        selected_mat_values(source.getvalue(),{'cdk2incIF':[3]})


def test_calibration_membership_follows_identity_not_row_position():
    ids=np.arange(102)
    a=split('london','WT',ids)
    b=split('london','WT',ids[::-1])
    np.testing.assert_array_equal(a,b[::-1])
    assert np.count_nonzero(a<0)==70
    np.testing.assert_array_equal(np.bincount(a[a>=0]),np.repeat(8,4))


def test_native_p21_observation_reads_only_free_cdk2():
    from repeat_p21_cdk2_rank122_model import observation
    states=np.zeros((80,7));states[:,5]=np.arange(80);states[:,6]=79-states[:,5]
    query=np.array([.1,.5,.9])
    predictions=observation(query,states)
    assert np.all(np.diff(predictions)<0)
    states[:,0:5]=22
    np.testing.assert_equal(observation(query,states),predictions)


def test_model_identifiers_and_ablation_are_consistent_with_query_order():
    from repeat_p21_cdk2_rank122_model import forecasts
    rng=np.random.default_rng(42)
    x=rng.random((64,2));fold=split('test','1',np.arange(64))
    y=.9-x[fold>=0,0]+.02*x[fold>=0,1]
    native=rng.random((70,7))
    states={name:native.copy() for name in ('intact','clearance_disabled','p53_disabled')}
    methods,weight=forecasts(x,fold,y,states,ensemble_only=True)
    assert all(v.shape==(32,) and np.all(np.isfinite(v)) for v in methods.values())
    assert set(weight['intact'])=={'inverse_cdk2','ridge','quadratic','barr'}
    assert 'barr' not in weight['ablated']
    np.testing.assert_array_equal(methods['candidate'],methods['clearance_stack'])


def test_uncertainty_compares_to_best_equal_input_competitor_at_every_draw():
    from repeat_p21_cdk2_rank122_score import summarize
    labels=np.arange(12.);rank=(labels+.5)/12
    methods=['candidate','matched_ablation','competitor']
    values=np.column_stack([rank,.9*rank,.8*rank])
    summary=summarize([('one',labels,values)],methods,iterations=25)
    assert summary['field']['candidate']['mae']==0
    assert summary['strongest']=='matched_ablation'
    assert summary['candidate_rank']==1
    assert summary['observed_cells']==12 and summary['physical_units']==1


def test_diagnostic_checks_the_actual_issued_mixture():
    from repeat_p21_cdk2_rank122_diagnosis import reconstruct
    columns={'intact':np.array([.25,.75]),'inverse_cdk2':np.array([.1,.9]),
             'ridge':np.array([.8,.2]),'quadratic':np.array([.4,.6])}
    weights={'barr':.5,'inverse_cdk2':.2,'ridge':.2,'quadratic':.1}
    issued=.5*columns['intact']+.2*columns['inverse_cdk2']+.2*columns['ridge']+.1*columns['quadratic']
    assert reconstruct(columns,weights,issued)<1e-14
    with pytest.raises(AssertionError):
        reconstruct(columns,weights,issued[::-1])
