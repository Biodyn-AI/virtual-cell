from itertools import product

import numpy as np

from repeat_turnover_exact_donors import compare_donors


def test_composition_weights_match_every_ordered_draw_and_original_gene_weighting():
    observed = np.array([[0., 1., np.nan], [0., 1., 1.], [1., 0., 0.]])
    forecasts = np.array([[0., .5, 1.], [0., .5, 1.], [1., .5, 0.]])
    genes = np.array(['a', 'a', 'b'])
    names = ['native', 'middle', 'flipped']
    report = compare_donors(genes, forecasts, observed, names, 'native')
    wins = 0
    for selected in product(range(3), repeat=3):
        measured = observed[:, selected]
        counts = np.isfinite(measured).sum(axis=1)
        target = np.divide(np.nansum(measured, axis=1), counts,
                           out=np.full(3, np.nan), where=counts > 0)
        loss = np.abs(forecasts - target[:, None])
        errors = np.array([np.nanmean(loss[genes == gene], axis=0) for gene in set(genes)]).mean(0)
        wins += errors[0] < min(errors[1:])
    assert report['ordered_draws'] == 27 and len(report['compositions']) == 10
    assert report['strict_win_draws'] == wins
    assert sum(case['multiplicity'] for case in report['compositions']) == 27
