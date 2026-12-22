import itertools

import numpy as np

from scripts.repeat_three_drug_resolution import brier_components


def test_response_weighting_and_exact_within_tissue_permutation():
    probabilities = np.array([.9, .3, .7, .4, .6])[:, None, None]
    labels = np.array([1., .5, 0., 1., 0.])[:, None]
    lineages = np.array(['a', 'a', 'a', 'b', 'b'])
    weights = np.array([2, 0, 1, 1, 1])
    out = brier_components(labels, probabilities, lineages, weights[None, :])
    order = np.repeat(np.arange(len(weights)), weights)
    direct = ((labels[order, 0] - probabilities[order, 0, 0])**2).mean()
    shuffled = []
    for first in itertools.permutations(order[:3]):
        for second in itertools.permutations(order[3:]):
            lookup = np.array(first + second)
            shuffled.append(((labels[order, 0] - probabilities[lookup, 0, 0])**2).mean())
    np.testing.assert_allclose(out['brier'], direct)
    np.testing.assert_allclose(out['permuted_within_lineage_cost'], np.mean(shuffled) - direct)
    np.testing.assert_allclose(out['brier'], out['response_variance'] + out['squared_mean_bias']
                               - out['between_lineage_skill'] - out['within_lineage_skill'])


def test_weighted_multimethod_results_match_expanded_donors_in_each_draw():
    random = np.random.default_rng(108)
    labels = random.choice([0, .5, 1.], size=(9, 3))
    forecasts = random.random((9, 3, 5))
    weights = random.multinomial(9, np.full(9, 1/9), 6)
    tissues = np.array(['one'] * 4 + ['two'] * 4 + ['three'])
    out = brier_components(labels, forecasts, tissues, weights)
    for i, count in enumerate(weights):
        rows = np.repeat(np.arange(9), count)
        direct = ((forecasts[rows] - labels[rows, :, None])**2).mean(0)
        np.testing.assert_allclose(out['brier'][i], direct, atol=1e-14)
        np.testing.assert_allclose(out['between_lineage_skill'][i] + out['within_lineage_skill'][i],
                                   out['response_variance'][i] + out['squared_mean_bias'][i] - direct, atol=1e-14)


def test_no_information_in_constant_scores_or_singleton_lineages():
    labels = np.array([[0, 1], [.5, 1], [1, 0]])
    forecasts = np.full((3, 2, 4), .4)
    out = brier_components(labels, forecasts, np.array(['a','b','c']), np.ones((1,3)))
    for k in ('within_lineage_skill','between_lineage_skill','permuted_within_lineage_cost'):
        np.testing.assert_allclose(out[k],0,atol=1e-14)
