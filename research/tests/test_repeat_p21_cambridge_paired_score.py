import numpy as np
from repeat_p21_cambridge_paired_score import correlations


def test_rank_correlation_handles_ties_flat_answers_and_reverse_order():
    truth=np.array([1.,1.,3.,5.])
    predictions=np.column_stack([truth,np.ones(4),-truth])
    np.testing.assert_allclose(correlations(truth,predictions),[1,0,-1])
    np.testing.assert_allclose(correlations(np.ones(4),predictions),[0,0,0])
