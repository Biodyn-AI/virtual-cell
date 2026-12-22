"""Direct small examples for marker-specific public benchmark comparisons."""
import numpy as np
import pytest

from scripts.repeat_protein_marker_advantage import compare, public_names


def direct(own, rivals, sample):
    reference = rivals[sample].mean(axis=0).min(axis=1)
    target = own[sample].mean(axis=0)
    numerator = np.append(reference-target, (reference-target).mean())
    return np.column_stack((numerator, 100*numerator/np.append(reference, reference.mean())))


def test_select_each_marker_again_in_each_sample():
    own = np.array([[1., 5.], [1., 4.], [5., 8.]])
    rivals = np.array([[[1., 8.], [9., 7.]], [[2., 4.], [9., 5.]], [[8., 1.], [4., 7.]]])
    panel = compare(own, rivals, 1, repeats=257)
    np.testing.assert_array_equal(panel['winners'], [0, 1])
    indices = np.random.default_rng([585, 1]).integers(3, size=(257, 3))
    expected = np.stack([direct(own, rivals, sample) for sample in indices])
    np.testing.assert_allclose(panel['draws'], expected, atol=1e-12)
    np.testing.assert_allclose(panel['points'], direct(own, rivals, [0, 1, 2]), atol=1e-12)
    for i in range(3):
        np.testing.assert_allclose(panel['omissions'][i],
                                   direct(own, rivals, np.delete(np.arange(3), i)), atol=1e-12)
    for i, err in enumerate([.05, .025, .00625, .05/30]):
        np.testing.assert_allclose(panel['limits'][i],
                                   np.quantile(expected, [err/2, 1-err/2], axis=0), atol=1e-12)
    np.testing.assert_array_equal(panel['wins'], [1, 2, 2])
    assert panel['points'][-1, 1] != pytest.approx(panel['points'][:-1, 1].mean())


def test_ties_do_not_count_as_wins():
    tied = compare(np.ones((4, 2)), np.ones((4, 2, 3)), 0, repeats=64)
    for key in ('wins', 'points', 'limits', 'omissions', 'draws', 'winners'):
        assert np.all(tied[key] == 0)


@pytest.mark.parametrize('bad', [np.zeros((2, 3, 4)), np.ones((3, 3, 2)),
                                 np.ones((2, 2, 1)), np.full((2, 3, 1), np.nan)])
def test_invalid_losses_rejected(bad):
    with pytest.raises(ValueError):
        compare(np.ones((2, 3)), bad, 0, repeats=64)


def test_public_rosters():
    names = [str(i) for i in range(38)] + ['cytovi']
    entries = public_names(names, ranks=False)
    assert len(set(entries)) == len(entries) == 780
    assert '0+cytovi' in entries
    entries = public_names(names[:31], ranks=True)
    assert len(set(entries)) == len(entries) == 2852
    assert '25:projected/0+projected/30' in entries
    assert '0+projected/30' not in entries
