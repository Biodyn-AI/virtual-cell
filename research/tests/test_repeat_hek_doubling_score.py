import numpy as np

from repeat_hek_doubling_score import resample_gains, sister_scores


def test_joint_resampling_preserves_chromosome_pairing_and_keeps_a_tied_rival():
    losses = np.array([[0.1, 0.1, 0.5], [0.2, 0.2, 0.6], [0.3, 0.3, 0.4]])
    gains = resample_gains([losses, 2 * losses], 0, np.array(["A", "A", "B"]), 129, 10)
    np.testing.assert_array_equal(gains, np.zeros((129, 2)))
    losses[:, 1] += 0.3
    gains = resample_gains([losses, 2 * losses], 0, np.array(["A", "A", "B"]), 137, 11)
    np.testing.assert_allclose(gains[:, 1], 2 * gains[:, 0])


def test_sister_curve_uses_other_cultures_and_scores_models_on_the_same_rows():
    obs = np.array([[[10, 0], [20, 10], [10, 10]], [[0, 0], [10, 5], [0, 0]]])
    output = sister_scores(obs, np.full((2, 1), 0.5), ["test"])
    assert output[1]["genes"] == 1 and output[1]["sister_mae"] == 0
    assert output[0]["genes"] == 1 and abs(output[0]["sister_mae"] - 2/3) < 1e-14
    assert output[0]["model_mae"]["test"] == 0.5


def test_each_laboratory_retains_its_own_observed_genes_in_shared_chromosome_draws():
    import numpy as np
    from repeat_hek_doubling_score import resample_measured_gains, resample_gains
    units = np.array(['a', 'a', 'b', 'b'])
    first = np.array([[0., 1.], [7., 8.], [12., 15.], [3., 6.]])
    second = np.array([[0., 2.], [1., 4.], [3., 5.], [2., 5.]])
    complete = np.ones(4, dtype=bool)
    result, rejected = resample_measured_gains([first, second], 0, units, [complete, complete], 512, 8)
    np.testing.assert_allclose(result, resample_gains([first, second], 0, units, 512, 8))
    assert rejected == 0
    use_first = np.array([True, False, True, False])
    use_second = ~use_first
    first[~use_first] = np.nan
    second[~use_second] = np.nan
    values, _ = resample_measured_gains([first, second], 0, units, [use_first, use_second], 512, 8)
    assert set(values[:, 0]) == {1., 2., 3.}
    assert set(values[:, 1]) == {3.}
