import numpy as np
import pytest

from scripts.repeat_percentile_cohort_public import pool, center


def test_pooled_ranks_are_specific_to_the_participant():
    a = np.arange(128)[:, None] + np.zeros((128, 6), int)
    q = [a[:3], a[:5]+900]
    train, labels, queries = pool([a, a+900], [a, a+900], q)
    assert train.shape == (256, 18)
    assert queries.shape == (8, 18)
    np.testing.assert_array_equal(labels[:128], labels[128:])
    np.testing.assert_array_equal(labels[:128, 0], (np.arange(128)+.5)/128)
    np.testing.assert_allclose(queries[:, 12:], np.log1p(np.vstack(q))/2)
    with pytest.raises(ValueError):
        pool([a, a], [a, a[:-1]], q)


def test_center_each_participant_before_clipping():
    raw = np.repeat(np.array([-1., 1., 2., .8, .9])[:, None], 6, 1)
    runs = center(raw, [3, 2])
    for sel, entry in zip([raw[:3], raw[3:]], runs):
        np.testing.assert_allclose(entry[0], sel.clip(0, 1))
        np.testing.assert_allclose(entry[1], (sel-sel.mean(0)+.5).clip(0, 1))
    with pytest.raises(ValueError):
        center(raw, [2, 2])
    with pytest.raises(ValueError):
        center(raw*np.nan, [3, 2])
