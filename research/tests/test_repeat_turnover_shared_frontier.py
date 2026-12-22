import numpy as np

from repeat_turnover_shared_frontier import common_bound


def test_incompatible_optima_certify_an_unavoidable_one_third_shortfall():
    predictions = [np.array([[.2, .4], [.2, .4]]), np.array([[.3, .2]])]
    target = [np.zeros(2), np.zeros(1)]
    # Normalize each site by its strongest .2 error. Equalizing the two relative
    # excess losses gives 1/3 weight on the second member and 1/3 excess loss.
    report = common_bound(predictions, target, [.2, .2], ['first', 'second'])
    np.testing.assert_allclose(report['relative_minimum_worst_excess'], 1/3, atol=1e-8)
    np.testing.assert_allclose(report['weights']['second'], 1/3, atol=1e-8)
    assert 0 <= report['primal_dual_gap'] < 1e-8


def test_shared_complementarity_can_beat_both_individual_winners():
    predictions = [np.array([[0., 1.], [1., 0.]]), np.array([[.2, .8], [.8, .2]])]
    target = [np.full(2, .5), np.full(2, .5)]
    report = common_bound(predictions, target, [.5, .3], ['first', 'second'])
    np.testing.assert_allclose(report['relative_minimum_worst_excess'], -1., atol=1e-8)
    np.testing.assert_allclose(report['site_errors'], [0., 0.], atol=1e-8)


def test_pricing_finds_an_initially_inferior_member_needed_by_the_optimum():
    matrix = np.array([[.3, .7, .9], [.7, .3, .9]])
    report = common_bound([matrix, matrix], [np.full(2, .6), np.full(2, .6)],
                          [.2, .2], ['left', 'right', 'high'])
    assert report['iterations'] > 1
    np.testing.assert_allclose(report['weights']['high'], .25, atol=1e-8)
    np.testing.assert_allclose(report['site_errors'], [0., 0.], atol=1e-8)
