import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_program_regression_transfers_only_aligned_source_residuals():
    from competitive_feng_expand30 import program_loadings

    x = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    y = x @ np.array([[3.0, 2.0], [-1.0, 4.0]]) + 7
    basis = np.eye(2)
    load = program_loadings(x, basis, y)
    np.testing.assert_allclose(x @ load, y - 7, atol=1e-13)


def test_validation_tie_does_not_replace_baseline_and_both_metrics_are_required():
    from competitive_feng_expand30 import choose

    table = {
        'direct': (1.0, 0.2),
        'tie': (1.0, 0.2),
        'bad_identity': (0.5, 0.1),
        'bad_error': (1.5, 0.4),
    }
    assert choose(table, 'direct') == 'direct'
    table['good'] = (0.9, 0.21)
    assert choose(table, 'direct') == 'good'


def test_portable_prediction_composes_diagonal_and_transferred_gene_program():
    from competitive_feng_expand30 import predict

    fit = dict(
        source_center=np.array([10.0, 20.0]),
        receiving_center=np.array([1.0, 2.0]),
        slope=np.array([2.0, 3.0]),
        scale=np.array([2.0, 1.0]),
        basis=np.array([[1.0, 0.0]]),
        loadings=np.array([[1.0, -1.0]]),
    )
    source = np.array([[12.0, 22.0], [10.0, 20.0]])
    np.testing.assert_allclose(predict(fit, source), [[6.0, 7.0], [1.0, 2.0]])
    fit.update(basis=np.empty((0, 2)), loadings=np.empty((0, 2)))
    np.testing.assert_allclose(predict(fit, source), [[5.0, 8.0], [1.0, 2.0]])


def test_diagnostic_preserves_measured_order_after_absent_target_is_dropped():
    from competitive_feng_expand30 import measured_positions

    assert measured_positions(['A', 'B', 'C'], ['C', 'A']) == [2, 0]


def test_predict_diagonal_uses_expanded_fit_without_program_components():
    from competitive_feng_expand30 import predict

    fit = {
        'source_center': np.array([2.0]),
        'receiving_center': np.array([3.0]),
        'slope': np.array([0.5]),
    }
    np.testing.assert_array_equal(predict(fit, np.array([[4.0]]), add_program=False), [[4.0]])
