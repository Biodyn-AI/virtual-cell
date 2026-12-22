import numpy as np
import pytest

from scripts.repeat_citrate_condensation import (
    blend_precursors,
    donor_scores,
    fit_condensation,
    predict_citrate,
)


def test_pure_input_counts_add_and_recover_all_mass():
    malate = np.array([[0, 0, 1, 0, 0], [1, 0, 0, 0, 0]])
    acetyl = np.array([[0, 0, 1], [.2, .8, 0]])
    np.testing.assert_equal(blend_precursors(malate, acetyl),
                            [[0, 0, 0, 0, 1, 0, 0], [.2, .8, 0, 0, 0, 0, 0]])


def test_rare_precursor_and_no_enrichment_preserve_measured_zero():
    x = np.array([[.8, .03, .04, .13, .9, .04, .035, .02, .005, .87],
                  [.9, .01, .01, .08, .95, .02, .02, .01, 0., .94]])
    y = np.array([[.87, .04, .06, .02, .01, 0., 0.],
                  [.94, .02, .03, .01, 0., 0., 0.]])
    fitted = fit_condensation(x, y)
    held = np.array([[1., 0, 0, 0, 1., 0, 0, 0, 0, 1.],
                     [.8, .03, .04, .13, .6, .2, .1, .1, 0, .95]])
    out = predict_citrate(fitted, held)
    np.testing.assert_equal(out[:, 0], held[:, -1])
    np.testing.assert_allclose(out.sum(axis=1), 1)
    assert np.all(out >= 0)
    with pytest.raises(ValueError):
        predict_citrate(fitted, held[:, :9])


def test_repeated_tissue_fragments_are_averaged_inside_donor():
    # The donor with three fragments receives the same weight as the donor with one.
    a = np.array([[1., 2.], [1., 2.], [4., 2.], [4., 6.]])
    rows = donor_scores(a, np.array(['a', 'a', 'a', 'b']))
    np.testing.assert_allclose(rows, [[2., 2.], [4., 6.]])


def test_reselection_retains_competitors_that_win_different_resamples():
    from scripts.repeat_citrate_score import compare

    errors = np.array([[.2, .5, .1], [.2, .1, .5]])
    draws = np.array([[0, 2], [1, 1], [2, 0]])
    scored = compare(errors, ['chosen', 'left', 'right'], 0, draws)
    np.testing.assert_allclose(scored['gain'], .1)
    np.testing.assert_allclose(scored['interval'][0], -.1)
    assert scored['interval'][1] < .1
    assert scored['rank'] == 1
