import numpy as np
from repeat_drug_reference_cells import reference_corrections


def test_scaffold_weights_give_equal_mass_to_compounds_and_scaffolds():
    from repeat_drug_reference_cells import scaffold_weights

    weights = scaffold_weights(["S", "S", "S", "T"], ["a", "a", "b", "c"])
    np.testing.assert_allclose(weights, [.125, .125, .25, .5])


def test_monotone_midpoint_pools_reversed_neighbors():
    from repeat_drug_reference_cells import monotone_middle

    doses = np.tile([0., 1., 1.5, 3., 4.], (2, 1))
    neighbors = np.array([[1., .4, .8, .2], [1., .8, .4, .2]])
    np.testing.assert_allclose(monotone_middle(doses, neighbors), [.6, .7])


def test_calibration_curve_cannot_influence_its_own_residual_interval():
    from repeat_drug_reference_cells import residual_intervals

    observed = np.array([4., 3., 2., np.nan])
    prediction = np.zeros(4)
    units = np.array(["A", "A", "B", "C"])
    drugs = np.array(["a", "a", "b", "c"])
    before = residual_intervals(prediction, observed, np.ones(4), units, drugs)
    observed[0] = 100.
    after = residual_intervals(prediction, observed, np.ones(4), units, drugs)
    np.testing.assert_array_equal(before[:2], after[:2])
    assert after[-1,-1] > before[-1,-1] and np.all(np.diff(after, axis=1) >= 0)


def test_crossed_scaffold_resampling_renormalizes_after_a_missing_compound():
    from repeat_drug_reference_cells import crossed_scaffold_weights

    # In the second draw, lineage zero and its entire first compound disappear.
    # The second compound then represents the whole first scaffold.
    weight = crossed_scaffold_weights(
        [0, 0, 0, 1], [0, 0, 1, 2], [0, 0, 1, 1], [0, 1, 1, 1],
        [[1, 1], [1, 1]], [[1, 1], [0, 2]], [[1, 1], [1, 1]],
    )
    np.testing.assert_allclose(weight, [[.125, .125, .25, .5], [0, 0, .5, .5]])


def test_identical_neighbors_give_equal_reference_weight():
    target = np.array([[.91, .75, .44, .23]])
    refs = np.tile(target[:, None, :], (1, 8, 1))
    errors = np.arange(8, dtype=float)[None, :]
    got = reference_corrections(target, refs, errors)
    assert np.isclose(got[0,0], errors.mean())
    assert np.isclose(got[0,1], errors.mean())
    assert np.isclose(got[0,2], np.median(errors))


def test_matched_shape_dominates_and_is_reference_order_invariant():
    rng = np.random.default_rng(42)
    query=rng.normal(size=(4,4))
    refs=np.repeat(query[:,None,:],8,axis=1)
    refs[:,1:] += 1
    errors=np.zeros((4,8));errors[:,0]=.6
    got=reference_corrections(query,refs,errors)
    assert np.all(got[:,1]>got[:,0])
    np.testing.assert_allclose(got,reference_corrections(query,refs[:,::-1],errors[:,::-1]))
