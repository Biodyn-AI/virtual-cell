import numpy as np


def test_a_nonzero_background_and_gene_rate_can_be_recovered_from_the_grid():
    from repeat_hek_read_kinetics import fit_clearance, clearance
    rate = np.linspace(.015, .8, 24)
    recent = np.linspace(.08, .68, 24)[::-1]
    scale = np.full(24, .24)
    truth = clearance(recent, rate, scale, 2., (1.5, .05, .25))
    fitted = fit_clearance(recent, rate, scale, 2., truth)
    np.testing.assert_allclose(clearance(recent, rate, scale, 2., fitted), truth, atol=1e-14)
    assert fitted == (1.5, .05, .25)


def test_weight_selection_recovers_an_exact_interior_mixture():
    from repeat_hek_read_kinetics import select_weights
    rng = np.random.default_rng(116)
    components = rng.random((60,3))
    truth = components @ [.3,.2,.5]
    np.testing.assert_allclose(select_weights(components, truth), [.3,.2,.5])
