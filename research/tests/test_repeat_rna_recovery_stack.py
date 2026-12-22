import numpy as np


def test_repeated_forecasts_and_a_perfect_component():
    from repeat_rna_recovery_stack import select_weights
    truth = np.arange(60) / 10
    cluster = np.repeat(np.arange(6), 10)
    perfect = np.column_stack([truth, truth + 1, truth + 2])
    np.testing.assert_array_equal(select_weights(perfect, truth, cluster)[0], [1., 0., 0.])
    copies = np.broadcast_to(truth[:,None], (len(truth), 3))
    weights, raw = select_weights(copies, truth, cluster)
    np.testing.assert_allclose(weights.sum(), 1)
    assert np.ptp(weights) < .051
    np.testing.assert_allclose(copies @ weights, truth)


def test_offset_reference_holds_out_its_own_anchor():
    from repeat_rna_recovery_stack import fit_offset
    source = np.arange(7, dtype=float)
    anchor = source - .5
    val, loo, shift = fit_offset(source, anchor, source, 2.)
    np.testing.assert_allclose(val, anchor)
    assert shift == -.5
    anchor[3] = 100
    _, changed, _ = fit_offset(source, anchor, source, 2.)
    assert changed[3] == loo[3]
