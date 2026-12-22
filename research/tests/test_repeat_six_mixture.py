import numpy as np
import pytest

from scripts import repeat_six_mixture as mix
from scripts.repeat_pattern_target import product


def fixture(seed):
    rng = np.random.default_rng(seed)
    predictions = {}
    for arm in mix.ARMS:
        predictions[arm] = {k: rng.dirichlet(np.ones(64), 32)
                            for k in ('pattern', 'direct_pattern', 'factorized', 'independent')}
    return predictions, rng.integers(64, size=128), rng.integers(64, size=32)


def test_normalized_dictionary_and_marginals():
    heads, observed, actual = fixture(12)
    bank = mix.bank(heads, observed)
    assert len(bank) == 23 and len(mix.BASE) == 19
    raw = heads['integrated']['pattern']
    assert np.array_equal(bank['integrated_pattern'], raw)
    power = raw**1.2
    np.testing.assert_allclose(bank['integrated_pattern_sharp'], power / power.sum(1, keepdims=True))
    for law in bank.values():
        np.testing.assert_allclose(law.sum(1), 1.)
    weights = np.arange(19, dtype=float)
    weights /= weights.sum()
    pred = mix.apply(bank, weights)
    assert len(pred) == 25
    np.testing.assert_allclose(pred['stack'], sum(w*bank[k] for k, w in zip(mix.BASE, weights)))
    np.testing.assert_allclose(pred['recombined'], product(pred['stack'] @ mix.BITS))
    assert np.allclose(mix.gram(bank, actual).diagonal(),
                       [np.square(bank[k] - np.eye(64)[actual]).sum(1).mean() for k in mix.BASE])


def test_exclusion_study_weighting_and_objective():
    grams = {}
    for site, n in zip('abc', [1, 2, 4]):
        grams[site] = []
        for i in range(n):
            heads, observed, labels = fixture(10*ord(site)+i)
            grams[site].append(mix.gram(mix.bank(heads, observed), labels))
    fitted = mix.fit(grams, 'a')
    assert abs(fitted.sum() - 1.) < 1e-10 and fitted.min() >= 0
    matrix = np.mean([np.mean(grams[k], axis=0) for k in 'bc'], axis=0) + .0001 * np.eye(19)
    assert fitted @ matrix @ fitted <= matrix.diagonal().min()+1e-10
    grams['a'] = []
    grams['b'] *= 10
    np.testing.assert_allclose(mix.fit(grams, 'a'), fitted, atol=1e-8)
    with pytest.raises(ValueError):
        mix.fit(grams, 'z')


def test_malformed_stack_and_missing_channels():
    sample = dict(x=np.ones((128, 7)), query=np.ones((768, 7)))
    with pytest.raises(ValueError):
        mix.forecasts({}, sample)
    heads, observed, _ = fixture(10)
    with pytest.raises(ValueError):
        mix.apply(mix.bank(heads, observed), np.zeros(19))
