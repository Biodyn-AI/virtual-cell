"""Hand calculations for protocol 312 and its negative controls."""
import numpy as np
import pytest

from scripts.repeat_viability_dose_trend import combine


def test_thresholds_and_mixture():
    signals = np.array([[[100., 90., 85.], [95., 90., 85.]],
                        [[107., 70., 30.], [99., 90., 70.]],
                        [[99., 98., 97.], [99., 98., 75.]]])
    candidate = combine(signals, *[np.full((3, 3, 3), k) for k in (20., 60., 80., 40.)])
    np.testing.assert_array_equal(candidate[0], [[30, 30, 30], [30, 30, 30.75], [30, 30.75, 31.5]])
    np.testing.assert_array_equal(candidate[1], [[73, 71.5, 70], [71.5, 70, 68.5], [70, 68.5, 67]])
    np.testing.assert_array_equal(candidate[2], np.full((3, 3), 50.))


def test_controls_and_symmetry():
    rng = np.random.default_rng(312)
    signals = rng.uniform(55., 102., (16, 2, 3))
    signals[:4, 0, 0] = 100.
    bank = rng.uniform(0., 110., (4, 16, 3, 3))
    regular = combine(signals, *bank)
    omission = combine(signals, *bank, mode='omit')
    reverse = combine(signals, *bank, mode='reverse')
    np.testing.assert_allclose((regular+reverse)/2., omission)
    fixed = combine(signals, *bank, mode='fixed')
    assert abs(abs(fixed-omission).max()-2.) < 1.e-10
    override = combine(signals, *bank, weights=np.ones(len(signals)))
    np.testing.assert_allclose(override[:, 1, 1], (.75*bank[2]+.25*bank[3])[:, 1, 1])
    flipped = combine(signals[::-1, ::-1], *bank[:, ::-1].transpose(0, 1, 3, 2))
    np.testing.assert_allclose(regular, flipped[::-1].transpose(0, 2, 1))


def test_bad_inputs():
    bank = np.ones((4, 1, 3, 3))
    signals = np.ones((1, 2, 3))
    for options in [dict(mode='other'), dict(weights=np.array([.3])), dict(weights=np.ones(3))]:
        with pytest.raises(ValueError):
            combine(signals, *bank, **options)
    with pytest.raises(ValueError):
        combine(signals, *(bank*np.nan))
