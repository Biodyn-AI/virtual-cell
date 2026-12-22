import numpy as np
from scripts.robustness1095 import retrieval_pair, controls


def test_ties_with_missing_columns():
    y=np.c_[np.eye(3),[np.nan,1,1]]
    np.testing.assert_allclose(retrieval_pair(y,np.ones_like(y)),[1/3,1/3])
    np.testing.assert_allclose(retrieval_pair(y,np.eye(3,4)),[1,1])


def test_smoothing_change_same_across_ablations():
    basis={'kernel':np.ones((2,3)),'ridge':np.zeros((2,3)),
           'nearest':np.ones((2,3))*.4,'smooth':np.ones((2,3))*.3}
    for key in ('complete','without_atlas','without_creeds','training_only'):
        p=np.full((2,3),float(len(key)))
        basis['prior_'+key]=p
        basis['fixed_'+key]=.3*.4+.7*(.5+.25*p+.125*.4)
    basis['smooth1092']=.3*.3+.7*(.5+.25*basis['prior_complete']+.125*.3)
    basis['common_fixed']=basis['nearest']
    output=controls(basis)
    assert 'common_fixed' not in output
    np.testing.assert_allclose(output['smooth_without_creeds']-output['fixed_without_creeds'],
                               output['smooth1092']-output['fixed_complete'])
