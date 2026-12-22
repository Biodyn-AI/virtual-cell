import numpy as np
import pandas as pd
from repeat_rna_external_kinetics import unique_coordinates, anchored_forecast


def test_symbol_matched_to_unique_compatible_chromosome_strand_and_interval():
    g = [
        ("A", "ENSG1", "chr1", "+", 100, 250),
        ("A", "ENSG2", "chr1", "+", 150, 250),
        ("B", "ENSG3", "chr2", "-", 400, 520),
        ("C", "ENSG4", "chr3", "+", 500, 505),
    ]
    f = pd.DataFrame(
        {
            "feature_ID": ["A", "B", "C"],
            "seqnames": ["chr1", "chr2", "chr3"],
            "strand": ["+", "-", "+"],
            "start": [110, 440, 900],
            "end": [220, 480, 1000],
        }
    )
    assert unique_coordinates(g, f) == {"B": "ENSG3"}


def test_identical_external_reference_rates_reduce_to_shared_baseline():
    c = np.array([[80, 20, 20, 6, 40, 60, 10, 20], [900, 100, 10, 30, 800, 200, 7, 10]])
    zero = np.zeros(2)
    a = anchored_forecast(c, zero, 0.3, 0.12, 0.5)
    b = anchored_forecast(c, zero, 0.3, 0.12, 1)
    np.testing.assert_array_equal(a, b)
    # A faster known historical rate should lower the predicted retention.
    fast = anchored_forecast(c, np.array([1.0, 1.0]), 0.3, 0.12, 1)
    assert np.all(fast < a)


def test_nested_corrections_never_consume_outer_fold_outcomes():
    from repeat_rna_external_kinetics import inner_baselines

    folds = np.repeat(np.arange(4), 4)
    sites = np.tile(["A", "B"], 8)
    counts = np.arange(16)[:, None]
    later = np.column_stack([np.arange(16), 100 - np.arange(16)])

    def fake(c, y, q, *_):
        assert np.all(folds[y[:, 0]] != 1)
        assert not set(y[:, 0]) & set(q.ravel())
        return np.full(len(q), 0.5)

    v = inner_baselines(counts, later, sites, folds, 1, fake)
    assert np.isnan(v[folds == 1]).all() and np.all(v[folds != 1] == 0.5)
