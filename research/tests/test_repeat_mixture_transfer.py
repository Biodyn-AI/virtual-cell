import numpy as np
import pytest
from scripts.repeat_mixture_transfer import apply, paired_studies


def test_reconstruct_new_predictions_and_retain_parent():
    # The entries are squared errors and do not mix linearly.
    scores = np.tile([4.,1.,2.25,2.],(8,1))
    methods = ['big','small','big+small','nominee']
    spec = {'names':['small','big'],'deploy':{'minimax':[.8,.2],'mean':[.5,.5]}}
    report = apply(scores,methods,spec,draws=500)
    np.testing.assert_allclose(report['mixtures'],np.tile([2.25,1.44],(8,1)))
    assert report['prior_vs_expanded']['winner']=='small'
    assert report['prior_vs_expanded']['loss']==2.
    assert report['prior_vs_expanded']['competitors']==5
    with pytest.raises(ValueError):
        apply(scores,methods,dict(spec,names=['nominee','big']),draws=500)


def test_disjoint_site_transfer_and_marker_specific_mixtures():
    a = np.array([[[1.,4.,2.25,2.],[4.,1.,2.25,2.]]]*5)
    b = a[:,::-1]
    result = paired_studies({'x':a,'y':b},['a','b','a+b','z'],['a','b'],['a','b'],draws=50)
    assert result['one_vector']['x']['conventional']['wins']==5
    assert result['per_target']['x']['conventional']['wins']==0
    assert result['per_target']['x']['conventional']['oracle_loss']==pytest.approx(1.)
    assert result['per_target']['x']['donors']==5
