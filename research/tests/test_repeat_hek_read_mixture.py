import numpy as np


def mixture_fixture():
    n = 96
    idx = np.arange(n)
    rng = np.random.default_rng(116)
    x = rng.random((n, 4))
    p = dict(fold=idx%4, site=np.where(idx%8<4,"Munich","Dallas"), genes=np.array([f"g{i}" for i in idx]),
             four_x=x, eight_x=x, four_recent=.1+.4*x[:,0], eight_recent=.05+.3*x[:,0],
             four_median=np.full(n,.2), eight_median=np.full(n,.15), four_scale=np.full(n,.2),
             eight_scale=np.full(n,.15), rate=.05+x[:,1], four_y=.02+.3*x[:,0],
             four_variance=.05+.3*x[:,0], eight_variance=.04+.2*x[:,0])
    return p


def test_changing_outer_historical_targets_cannot_change_the_selected_forecast():
    from repeat_hek_read_mixture import fit_scope

    p = mixture_fixture()
    rows = np.flatnonzero(p["fold"] == 2)
    first = fit_scope(p, 2, "Munich", rows, "eight")
    changed = dict(p, four_y=p["four_y"].copy())
    changed["four_y"][rows] = 100
    after = fit_scope(changed, 2, "Munich", rows, "eight")
    np.testing.assert_array_equal(first["fields"]["kinetic_mixture"], after["fields"]["kinetic_mixture"])
    assert np.isclose(first["weights"].sum(),1)
    assert np.all((first["fields"]["kinetic_mixture"]>=0) & (first["fields"]["kinetic_mixture"]<=1))
    assert set(first["context"]).isdisjoint(rows)
    assert first["native_y"].shape[0] == len(first["context"])
    for mode in ("direct", "residual"):
        assert "augmented_statistical_mixture/" + mode in first["fields"]
        name = "nested_augmented_statistical_mixture/" + mode
        np.testing.assert_array_equal(first["fields"][name], after["fields"][name])


def test_each_nested_augmented_inner_prediction_is_invariant_to_its_own_labels():
    from repeat_hek_read_mixture import cross_fitted_components, nested_augmented_predictions

    packet = mixture_fixture()
    # Share chromosomes across both labs, as in the actual pooled training context.
    training = np.flatnonzero(packet["fold"] != 3)
    def predictions(p):
        first_stage = cross_fitted_components(p, training)
        return nested_augmented_predictions(p, training, first_stage)

    original = predictions(packet)
    for fold in np.unique(packet["fold"][training]):
        held = packet["fold"][training] == fold
        alternate = dict(packet, four_y=packet["four_y"].copy())
        alternate["four_y"][training[held]] = 1 - packet["four_y"][training[held]]
        changed = predictions(alternate)
        for mode in ("direct", "residual"):
            assert original[mode].shape == (len(training), 3)
            assert np.isfinite(original[mode]).all()
            np.testing.assert_array_equal(original[mode][held], changed[mode][held])
            assert np.any(original[mode][~held] != changed[mode][~held])


def test_two_training_groups_use_prespecified_equal_weights_for_the_new_challenger():
    from repeat_hek_read_mixture import fit_scope

    packet = mixture_fixture()
    packet["fold"][packet["fold"] == 2] = 1
    held = np.flatnonzero(packet["fold"] == 3)
    fields = fit_scope(packet, 3, "pooled", held, "eight")["fields"]
    for mode in ("direct", "residual"):
        estimates = np.column_stack([fields[method + "/" + mode] for method in ("ridge", "boost", "extra")])
        np.testing.assert_allclose(fields["nested_augmented_statistical_mixture/" + mode], estimates.mean(axis=1))


def test_full_ablation_refits_the_mixture_and_agrees_when_background_is_zero():
    from repeat_hek_read_kinetics import clearance, select_weights
    from repeat_hek_read_mixture import blend_matrix, cross_fitted_components, fit_scope

    packet = mixture_fixture()
    rng = np.random.default_rng(11604)
    n = len(packet["rate"])
    packet["four_recent"] = rng.uniform(.03, .86, n)
    packet["eight_recent"] = rng.uniform(.01, .75, n)
    packet["rate"] = rng.uniform(.03, 1.4, n)
    packet["four_variance"] = np.zeros(n)
    held = np.flatnonzero(packet["fold"] == 2)
    for median in (.5, 0.):
        packet["four_median"] = np.full(n, median)
        packet["eight_median"] = np.full(n, median)
        packet["four_y"] = clearance(packet["four_recent"], packet["rate"], median, 2., (1., 0., .75))
        forecast = fit_scope(packet, 2, "pooled", held, "eight")
        training = forecast["context"]
        historical = cross_fitted_components(packet, training)
        ablated = ("no_background", "variance", "trees")
        expected_weights = select_weights(blend_matrix(historical, ablated), packet["four_y"][training])
        expected = blend_matrix(forecast["fields"], ablated) @ expected_weights
        whole = forecast["fields"]["kinetic_mixture_without_background"]
        np.testing.assert_array_equal(expected, whole)
        full = forecast["fields"]["kinetic_mixture"]
        if median:
            assert np.max(np.abs(full - whole)) > .01
        else:
            np.testing.assert_array_equal(whole, full)
