import numpy as np

from scripts.repeat_citrate_kidney import closed_spectrum, precursor_overlap


def test_missing_or_unclosed_spectra_rejected_even_with_plausible_m0():
    assert closed_spectrum([.6, .3, .11, None]) is None
    assert closed_spectrum([.6, .3, .11, -.02]) is None
    assert closed_spectrum([.6, .2, .08, .03]) is None
    np.testing.assert_allclose(closed_spectrum([.6, .3, .1, -.005]), [.6, .3, .1, 0])


def test_overlap_uses_all_ten_inputs_and_checks_display_roundoff():
    x = np.array([[.9, .01, .01, .08, .95, .02, .02, .01, 0., .94]])
    assert precursor_overlap(x, x)['within_0_001'] == 1
    assert precursor_overlap(x, x + .00008)['within_0_001'] == 1
    assert precursor_overlap(x, x + .02)['within_0_001'] == 0


def test_outcome_closes_to_measured_m0_and_rejects_empty_or_incomplete_shape():
    from scripts.repeat_citrate_kidney_score import outcome

    raw = [.96, .01, .01, 0, -.001, 0, 0]
    np.testing.assert_allclose(outcome(raw), [.96, .02, .02, 0., 0., 0., 0.])
    assert outcome([.96, 0., 0., 0., 0., 0., 0.]) is None
    assert outcome([.96, .01, .03, None, 0., 0., 0.]) is None
    np.testing.assert_equal(outcome([1., 0., 0., 0., 0., 0., 0.]), [1., 0., 0., 0., 0., 0., 0.])
