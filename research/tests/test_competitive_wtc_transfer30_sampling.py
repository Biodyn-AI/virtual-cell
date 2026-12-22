from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_sampling_candidates_in_degenerate_and_sparse_controls():
    from competitive_wtc_transfer30_sampling import forecast_sizes

    cells = sparse.csr_matrix([[2.0, 0.0, 3.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    by_size, p = forecast_sizes(cells, [1, 3], 5)
    np.testing.assert_array_equal(p, [1.0, 0.0, 0.25])
    for size in (1, 3):
        for method, x in by_size[size].items():
            np.testing.assert_array_equal(x[:2], [0.0, 0.0])
    assert by_size[1]['zero_detection'][2] == -0.75
    assert by_size[1]['binomial'][2] == -0.75
    assert by_size[3]['zero_detection'][2] == 0.0
    assert by_size[3]['binomial'][2] == 0.25
    only, _ = forecast_sizes(cells, [3], 5)
    np.testing.assert_array_equal(only[3]['resampled'], by_size[3]['resampled'])


def test_whole_cell_samples_use_original_rows_and_correct_axis():
    from competitive_wtc_transfer30_sampling import forecast_sizes

    cells = sparse.csr_matrix([[0.0, 3.0], [0.0, 3.0], [4.0, 0.0]])
    bank, _ = forecast_sizes(cells, [1, 2], 2, draws=511)
    mean = cells.toarray().mean(0)
    np.testing.assert_allclose(bank[1]['resampled'], np.array([0.0, 3.0]) - mean, atol=1e-6)
    np.testing.assert_allclose(bank[2]['resampled'], np.array([2.0, 1.5]) - mean, atol=1e-6)


def test_library_pooling_uses_only_matched_training_controls_and_preserves_order():
    from competitive_wtc_transfer30_states_sampling import pool

    x = np.array([[1.0, 2.0], [7.0, 6.0]])
    y = np.array([[3.0, 4.0], [5.0, 4.0]])
    labels, pooled, ns = pool(['A', 'B'], {'1': [50, 10], '2': [150, 50]}, {'1': x, '2': y})
    assert labels == ['A', 'B']
    np.testing.assert_allclose(pooled, [[2.5, 3.5], [5, 4]])
    np.testing.assert_array_equal(ns, [200, 50])


def test_predict_new_experiment_from_normalized_control_rows(tmp_path):
    from competitive_wtc_transfer30_sampling import predict

    cells = sparse.csr_matrix([[2.0, 0.0], [2.0, 3.0], [2.0, 0.0]])
    source = tmp_path / 'control.npz'
    sparse.save_npz(source, cells)
    genes = tmp_path / 'genes.txt'
    genes.write_text('A\nB\n')
    out = tmp_path / 'readout.npz'
    predict(source, genes, 3, 123, out)
    with np.load(out) as f:
        assert f['genes'].tolist() == ['A', 'B']
        assert f['n'] == 3
        np.testing.assert_array_equal(f['unchanged'], [0, 0])
        from competitive_wtc_transfer30_sampling import forecast_sizes

        expected, _ = forecast_sizes(cells, [3], 123)
        np.testing.assert_array_equal(f['resampled'], expected[3]['resampled'])


def test_score_preserves_matched_target_and_gene_order():
    from competitive_wtc_transfer30_states_sampling import aligned_errors

    predictions = {
        'targets': np.array(['A', 'B']),
        'genes': np.array(['x', 'y']),
        'resampled': np.array([[2.0, 4.0], [1.0, 6.0]]),
    }
    observed = {
        'targets': np.array(['B', 'A']),
        'genes': np.array(['y', 'z', 'x']),
        'h1_depth': np.array([[6.0, 7.0, 1.0], [5.0, 8.0, 2.0]]),
    }
    np.testing.assert_allclose(
        aligned_errors(predictions, observed, ['resampled'])['resampled'], [0.5, 0]
    )


def test_median_of_pooled_samples_agrees_with_direct_small_draws():
    from competitive_wtc_transfer30_pooled_sampling import pooled_forecasts

    x = sparse.csr_matrix([[0.0, 0.0], [3.0, 0.0], [0.0, 0.0]])
    y = sparse.csr_matrix([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 4.0]])
    banks = {'1': x, '2': y}
    sample = {'1': [2, 0], '2': [3, 2]}
    actual = pooled_forecasts(banks, sample, draws=31, block=1)
    xs = np.random.default_rng(77433).integers(x.shape[0], size=(200, 31))
    ys = np.random.default_rng(77434).integers(y.shape[0], size=(200, 31))
    a = x.toarray()[xs[:2]].sum(0)
    b = y.toarray()[ys[:3]].sum(0)
    correct = (
        np.median((a + b) / 5.0, axis=0) - np.asarray((2 * x.mean(0) + 3 * y.mean(0)) / 5.0).ravel()
    )
    np.testing.assert_allclose(actual['resampled'][0], correct, atol=1e-7)
    np.testing.assert_allclose(
        actual['resampled'][1],
        np.median(y.toarray()[ys[:2]].mean(0), axis=0) - np.asarray(y.mean(0)).ravel(),
        atol=1e-7,
    )
    # Distinct targets lack detections for different features depending on their covered libraries.
    np.testing.assert_allclose(actual['zero_detection'][1], [0.0, -1.0])


def test_sparse_control_median_matches_dense_odd_even_and_implicit_zeros():
    from competitive_wtc_transfer30_sampling import nonnegative_median

    a = np.array(
        [[1.0, 0.0, 3.0, 0.0], [4.0, 0.0, 0.0, 2.0], [6.0, 0.0, 0.0, 4.0], [5.0, 0.0, 0.0, 6.0]]
    )
    for length in (3, 4):
        np.testing.assert_array_equal(
            nonnegative_median(sparse.csr_matrix(a[:length])), np.median(a[:length], axis=0)
        )


def test_reserved_roster_excludes_previously_scored_targets_and_all_catalogue_output_genes():
    from competitive_wtc_transfer30_reserved import reserve

    targets, genes = reserve(['C', 'B', 'A', 'NT'], ['A', 'D'], ['B'], ['Q', 'A', 'B', 'C', 'D', 'E'])
    assert targets == ['C']
    assert genes == ['Q', 'E']


def test_optional_assay_normalization_preserves_zero_and_changing_nonzeros():
    from competitive_wtc_transfer30_states_sampling import normalize_controls

    cells = sparse.csr_matrix([[0.0, 2.0], [4.0, 0.0], [0.0, 0.0]])
    depths = np.array([2.0, 8.0, 4.0])
    np.testing.assert_allclose(
        normalize_controls(cells, depths, 10).toarray(),
        [[0.0, np.log1p(10)], [np.log1p(5), 0.0], [0.0, 0.0]],
    )
    import pytest

    with pytest.raises(ValueError):
        normalize_controls(cells, depths, 0)


def test_new_multilibrary_prediction_aligns_controls_and_sizes(tmp_path):
    from competitive_wtc_transfer30_pooled_sampling import predict

    cells = sparse.csr_matrix([[0.0, 1.0], [2.0, 0.0]])
    a = tmp_path / 'a.npz'
    b = tmp_path / 'b.npz'
    sparse.save_npz(a, cells)
    sparse.save_npz(b, cells)
    genes = tmp_path / 'genes.txt'
    genes.write_text('A\nB\n')
    out = tmp_path / 'out.npz'
    predict(genes, [('1', str(a), '3'), ('2', str(b), '4')], out)
    with np.load(out) as z:
        assert z['genes'].tolist() == ['A', 'B'] and z['samples'].tolist() == [3, 4]
        assert z['resampled'].shape == (2,) and z['unchanged'].tolist() == [0.0, 0.0]


def test_coverage_difference_includes_library_that_drops_below_threshold():
    from competitive_wtc_transfer30_reserved import coverage_discrepancies

    frozen = {
        '1': {'positive_control_n': 50, 'assigned_target_n': {'X': 51, 'Y': 20}},
        '2': {'positive_control_n': 50, 'assigned_target_n': {'X': 49, 'Y': 52}},
    }
    observed = {'X': {'1': 50}, 'Y': {}}
    assert coverage_discrepancies(frozen, observed, ['X', 'Y']) == [
        ('X', '1', 51, 50),
        ('Y', '2', 52, 0),
    ]
