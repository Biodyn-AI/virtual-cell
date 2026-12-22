import numpy as np
from scripts.organoid_fitness_intervals import interval_radius, donor_scores


def test_radius_uses_finite_order_statistic_and_validates_observed_support():
    residual = np.arange(20., dtype=float).reshape(10,2)
    residual[-1,1] = np.nan
    radius = interval_radius(residual, .8)
    np.testing.assert_array_equal(radius, [16.,15.])
    np.testing.assert_array_equal(interval_radius(residual[:1],.95), [np.inf,np.inf])


def test_boundary_counts_as_covered_and_misses_receive_the_interval_penalty():
    obs = np.array([[0.,2.,np.nan],[3.,-4.,0.]])
    covered,width,score = donor_scores(obs, np.zeros_like(obs), np.array([1.,2.,0.]), .8)
    np.testing.assert_allclose(covered,[1.,1/3])
    np.testing.assert_allclose(width,[3.,2.])
    np.testing.assert_allclose(score,[3.,2.+40./3.])


def test_depletion_nomination_compares_exactly_equal_budgets_even_with_ties():
    from scripts.organoid_fitness_intervals import nominations
    point=np.array([[-1.,-.8,-.4],[-.4,-.3,-.2]])
    truth=np.array([[-.7,-.3,-.6],[-.5,-.4,-.1]])
    output=nominations(truth,point,np.array([-.65,-.65,-.2]),np.array([.6,.1,.2]))
    assert output['upper_bound']['selected']==1 and output['upper_bound']['hits']==0
    assert output['point_matched']['selected']==output['static_matched']['selected']==1
    assert output['point_matched']['hits']==1 and output['static_matched']['hits']==1


def test_portable_interval_respects_reordered_target_names(tmp_path):
    from scripts.organoid_fitness_intervals import predict
    import pytest
    np.savez(tmp_path/'r.npz',genes=['A','B'],individual_43_90=[.1,.4])
    np.savez(tmp_path/'q.npz',ids=['sample'],genes=['B','A'],fitness=[[-1.,0.]],mode='anchored_433')
    predict(tmp_path/'r.npz',tmp_path/'q.npz',tmp_path/'out.npz',43,90)
    with np.load(tmp_path/'out.npz') as out:
        np.testing.assert_allclose(out['upper'],[[-.6,.1]])
    np.savez(tmp_path/'other.npz',ids=['s'],genes=['A'],fitness=[[0.]],mode='format')
    with pytest.raises(ValueError,match='anchored_433'):
        predict(tmp_path/'r.npz',tmp_path/'other.npz',tmp_path/'out.npz',43,90)
