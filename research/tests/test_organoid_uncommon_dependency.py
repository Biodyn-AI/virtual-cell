import numpy as np
from scripts.organoid_uncommon_dependency import top_indices, estimate_probability, swapped_precision


def test_empirical_probability_and_ties_use_effect_then_symbol():
    residual=np.array([[-.1,-.1,-.1], [.2,.2,.2]])
    point=np.array([[-.6,-.65,-.65]])
    np.testing.assert_array_equal(estimate_probability(point,residual),[[.5,.5,.5]])
    picks=top_indices(estimate_probability(point,residual),point,np.array(['B','Z','A']),2)
    assert picks.tolist()==[[2,1]]


def test_swapped_precision_omits_singletons_and_averages_distinct_donors():
    hit=np.array([[1.,.2,0],[.4,.8,0],[0,0,.5]])
    out=swapped_precision(hit,np.array(['a','a','b']))
    assert out['donors']==2 and np.isclose(out['matched'],.9) and np.isclose(out['swapped'],.3)


def test_portable_ranker_can_use_point_or_empirical_priority(tmp_path):
    from scripts.organoid_uncommon_dependency import predict
    np.savez(tmp_path/'p.npz',genes=['A','B'],residuals=[[0.,1.],[0.,1.]])
    np.savez(tmp_path/'q.npz',genes=['B','A'],fitness=[[-1.,-.6]],ids=['one'],mode='anchored_433')
    for ranking,expected in [('point','B'),('empirical','A')]:
        predict(tmp_path/'p.npz',tmp_path/'q.npz',tmp_path/'out.npz',1,ranking)
        with np.load(tmp_path/'out.npz') as out:
            assert out['genes'].tolist()==[[expected]]
