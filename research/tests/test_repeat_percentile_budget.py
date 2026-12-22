import numpy as np
import pytest

from scripts.repeat_percentile_budget import blocks, comparisons


def test_nested_disjoint_reference_sets():
    groups = list(blocks())
    assert len(groups) == 15
    for size in (16, 32, 64, 128):
        chunks = [idx for k,idx in groups if k == size]
        assert len(chunks) == 128//size
        assert all(len(idx) == size for idx in chunks)
        np.testing.assert_array_equal(np.concatenate(chunks), np.arange(128))


def test_person_average_and_best_are_selected_after_marker_aggregation():
    rng = np.random.default_rng(42)
    values = rng.uniform(size=(10, 15, 6))
    summary, pairs = comparisons(values)
    np.testing.assert_allclose(summary[:, 0], values[:, :8].mean((1,2)))
    np.testing.assert_allclose(summary[:, 1], values[:, 8:12].mean((1,2)))
    np.testing.assert_allclose(summary[:, 2], values[:, 12:14].mean((1,2)))
    np.testing.assert_allclose(summary[:, 3], values[:, -1].mean(1))
    np.testing.assert_allclose(pairs['best16_128'][:, 0], values[:, :8].mean(2).min(1))
    np.testing.assert_allclose(pairs['first16_128'][:, 0], values[:, 0].mean(1))
    assert len(pairs) == 6
    with pytest.raises(ValueError):
        comparisons(values[:, :-1])
