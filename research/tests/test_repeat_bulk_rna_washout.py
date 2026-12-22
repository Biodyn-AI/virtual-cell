import numpy as np
import pytest
from repeat_bulk_rna_washout import fold_inputs, average_donors


def test_pooled_rank_preserves_each_laboratorys_feature_scale_and_excludes_shared_genes():
    train = {'x':np.array([[1.],[2.],[3.],[11.],[12.],[13.]]),
             'site':np.repeat(['first','second'],3),'genes':np.tile(['g0','g1','g2'],2),
             'fold':np.tile([0,1,1],2)}
    query = {'x':np.array([[100.],[200.],[300.],[.1],[.2],[.3]]),
             'site':np.repeat(['third','fourth'],3),'genes':np.tile(['g0','new','another'],2),
             'fold':np.tile([0,1,1],2),'primary':np.ones(6,bool)}
    fit, take, x, q = fold_inputs(train,query,0,'pooled','rank')
    assert set(train['genes'][fit]).isdisjoint(query['genes'][take])
    np.testing.assert_array_equal(x.ravel(),[.25,.75,.25,.75])
    np.testing.assert_allclose(q.ravel(),[1/6,1/6])
    with pytest.raises(ValueError):
        invalid = dict(query,genes=np.tile(['g1','new','another'],2))
        fold_inputs(train,invalid,0,'pooled','rank')


def test_donor_average_rejects_mismatched_methods_and_weights_both_sources_equally():
    np.testing.assert_allclose(average_donors({'m':np.array([.1,.3])},{'m':np.array([.7,.5])})['m'], [.4,.4])
    with pytest.raises(ValueError):average_donors({'m':np.array([.1])},{'w':np.array([.1])})
