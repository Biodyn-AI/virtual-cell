import numpy as np
import pytest

from scripts.repeat_rna_sequence_retention import forecast, sequence_features
from scripts.repeat_rna_two_clock_transfer import forecast_panel


def test_missing_sequence_uses_training_median_and_an_explicit_indicator():
    score, available, interaction = sequence_features(
        ['ENSG1', 'ENSG2'], np.array([.2, .7]), {'ENSG1': 2.}, 1.5
    )
    np.testing.assert_equal(score, [2., 1.5])
    np.testing.assert_equal(available, [1., 0.])
    np.testing.assert_allclose(interaction, [.4, 1.05])


def test_sequence_table_rejects_nonfinite_estimates():
    with pytest.raises(ValueError):
        sequence_features(['A'], np.array([.2]), {'A': float('nan')}, 1.5)


def test_filtered_gene_and_missing_score_use_the_correct_chromosome_fold():
    genes = ['measured', 'too_shallow', 'unmeasured']
    chromosomes = [2, 1, 3]
    counts = np.tile([5, 15], (3, 2, 2, 1))
    counts[1] = [1, 2]
    exponents = {'0': 1., '1': 1.}
    folds = {
        '0': {'training_sequence_median': .1, 'intercept': .03, 'weights': {'available': .05}},
        '1': {'training_sequence_median': .2, 'intercept': -.04, 'weights': {'saluki': .1}},
    }
    eligible, physical = forecast_panel(genes, chromosomes, counts, exponents)
    accepted, estimates = forecast(genes, chromosomes, counts, 3., {'measured': 1.},
                                  {'exponents': exponents, 'folds': folds})
    np.testing.assert_equal(accepted, eligible)
    np.testing.assert_allclose(estimates, physical + [.08, -.02])


def test_forecast_matches_versioned_and_byte_identifiers_without_changing_returned_ids():
    # The third ID is an arbitrary label, whose numeric suffix is significant.
    expected_ids = ['ENSG00000000002', 'ENSG00000000001', 'control.2', 'unmeasured']
    actual_ids = np.array([b'ENSG00000000002.7', b'ENSG00000000001', b'control.2', b'unmeasured'])
    counts = np.tile([5, 15], (4, 2, 2, 1))
    counts[3] = [1, 2]
    chromosomes = [2, 3, 5, 1]
    fits = {k: {'training_sequence_median': .1, 'intercept': 0.,
                'weights': {'saluki': .2, 'available': .1}} for k in ('0', '1')}
    model = {'exponents': {'0': 1., '1': 1.}, 'folds': fits}
    stable = {'ENSG00000000001': .7, 'ENSG00000000002': .2, 'control.2': .5}
    qualified = {b'ENSG00000000001.3': .7, 'ENSG00000000002': .2, 'control.2': .5, 'control': .8}
    _, expected = forecast(expected_ids, chromosomes, counts, 3., stable, model)
    returned, actual = forecast(actual_ids, chromosomes, counts, 3., qualified, model)
    np.testing.assert_array_equal(returned, actual_ids[:3])
    np.testing.assert_array_equal(actual, expected)
    _, from_text = forecast(expected_ids, chromosomes, counts, 3., qualified, model)
    np.testing.assert_array_equal(from_text, expected)


@pytest.mark.parametrize('genes, scores', [
    (['ENSG00000000001', 'ENSG00000000001.2'], {}),
    (['a', 'b'], {'ENSG00000000001.1': .7, b'ENSG00000000001.2': .5}),
])
def test_forecast_rejects_ambiguous_gene_keys_even_for_excluded_rows(genes, scores):
    shallow = np.tile([1, 2], (2, 2, 2, 1))
    with pytest.raises(ValueError, match='unique'):
        forecast(genes, [1, 2], shallow, 3., scores, {'exponents': {'0': 1., '1': 1.}})
