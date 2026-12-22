"""Direct component tests use the exact same observations and paired sampling units."""
import numpy as np
from scripts.repeat_panel_component import differences, paired
from scripts.repeat_surface_network import GRID


def test_identical_distributions_have_zero_gain_including_overflow():
    y = np.array([[0, 100000], [1, 0]])
    a = np.broadcast_to(np.linspace(0, 1, len(GRID)-1), (*y.shape, len(GRID)-1))
    np.testing.assert_array_equal(differences(a, a, y), [0, 0])


def test_sign_and_integral_at_a_known_single_boundary():
    y = np.array([[1, 2]])
    truth = (y[..., None] <= GRID[:-1]).astype('f')
    other = truth.copy()
    other[0, 0, 0] = 1.
    np.testing.assert_allclose(differences(truth, other, y), [np.log(2), 0])
    np.testing.assert_allclose(differences(other, truth, y), [-np.log(2), 0])


def test_paired_estimate_keeps_marker_covariance():
    effects = np.array([[.2, -.1], [-.3, .4], [.5, -.4]])
    report = paired(effects, ['A', 'B'], ['pool1', 'pool1', 'pool2'])
    np.testing.assert_allclose(report['overall']['interval95'], [.05, .05])
    assert report['overall']['wins'] == 3
    assert report['A']['wins'] == 2
    assert report['A']['leave_group_out'][0] == .5
