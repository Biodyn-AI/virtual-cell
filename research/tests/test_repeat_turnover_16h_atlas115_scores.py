import numpy as np
from repeat_turnover_16h_atlas115_scores import replicates, observed_errors, missing_bounds, bootstrap


def test_biological_counts_preserve_ordered_resampling_multiplicity():
    assert sum(replicates(3).values())==27
    assert replicates(3)[(1,1,1)]==6
    assert replicates(2)=={(2,0):1,(1,1):2,(0,2):1}


def test_missing_bound_is_exact_against_one_equal_input_competitor():
    pred=np.array([[.2,.7],[.3,.55]])
    obs=np.array([.2,np.nan])
    np.testing.assert_allclose(missing_bounds(obs,pred),[[.125,.375]])
    seen,measure,err=observed_errors(np.c_[obs,obs],(1,1),pred)
    np.testing.assert_equal(seen,[True,False])
    np.testing.assert_equal(measure,[.2])
    np.testing.assert_allclose(err,[[0,.5]])


def test_refits_strongest_competitor_on_each_draw():
    t=np.ones((2,2))*.5
    p=np.array([[.7,.5,.9],[.7,.9,.5]])
    q=bootstrap(t,p,512,('conditional',),37)['conditional']
    assert q['strongest_interval95'][0]<-.19
    assert q['strongest_interval95'][1]<1e-10
    assert q['draws']==512


def test_exact_culture_inference_counts_ties_and_missing_preparations():
    from repeat_turnover_16h_atlas115_scores import culture_signs

    panels = [
        {'candidate': .2, 'linear': .3, 'forest': .2},
        {'candidate': .4, 'linear': .5, 'forest': .3},
        {'candidate': .1, 'linear': .2, 'forest': .3},
        {},
    ]
    report = culture_signs(panels, ['candidate', 'linear', 'forest'])
    assert report['comparators']['linear'] == {
        'better': 3, 'worse': 0, 'tied': 0, 'missing': 1, 'one_sided_p': .125,
    }
    assert report['comparators']['forest'] == {
        'better': 1, 'worse': 1, 'tied': 1, 'missing': 1, 'one_sided_p': .75,
    }
    assert report['all_competitors_p'] == .75
    identical = culture_signs([{'a': .3, 'b': .3}], ['a', 'b'])
    assert identical['all_competitors_p'] == 1.
