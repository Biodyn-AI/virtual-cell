import numpy as np
import pytest
from scripts import citrate1130 as model


def sample():
    return np.array([[.4, .1, .2, .3, .6, .1, .1, .1, .1, .55]])


def test_precursor_only_rejects_mass_and_matches_diluted_convolution():
    x = sample()
    with pytest.raises(ValueError):
        model.dilute(x, .5)
    acetyl = model.previous.precursor(x[:, :4])[0]
    acetyl = .5 * acetyl + np.array([.5, 0., 0.])
    np.testing.assert_allclose(model.dilute(x[:, :9], .5)[0], np.convolve(acetyl, x[0, 4:9]))


def test_anchor_matches_independent_quadratic_and_convolution():
    x = sample()
    m = x[0, 9]
    a = model.previous.precursor(x[:, :4])[0, 1:] + np.array([0., .5 * m])
    b = x[0, 5:9]
    u, v = a.sum(), np.sqrt(8) * b.sum()
    s = np.roots([u * v, -u - v, m]).min()
    q = (s * v + b.sum()) / 2
    p = (m - q) / (1 - q)
    truth = np.convolve(np.r_[1 - p, p * a / a.sum()], np.r_[1 - q, q * b / b.sum()])
    np.testing.assert_allclose(model.anchor(x)[0], truth[1:], atol=1e-14)


def test_conservation_and_permutation_invariance_with_and_without_response():
    rng = np.random.default_rng(1130)
    x = np.column_stack([rng.dirichlet(np.ones(k), 80) for k in (4, 5)] + [rng.uniform(size=80)])
    x[:2, -1] = [1., 1e-8]
    for response in (True, False):
        y = model.anchor(x, response)
        np.testing.assert_allclose(y.sum(1), x[:, -1], atol=1e-12)
        assert np.min(y) >= 0
        np.testing.assert_allclose(y[::-1], model.anchor(x[::-1], response))
        y = model.dilute(x[:, :9], .5, response)
        np.testing.assert_allclose(y.sum(1), 1.)


def test_holdout_and_weights():
    blocks = [('Wistar', 'A', sample(), np.ones((1, 6)), np.array([1])),
              ('Kentucky', 'B', sample(), np.zeros((1, 6)), np.array([1]))]
    x, y, weights, response = model.training(blocks, 'Kentucky')
    np.testing.assert_array_equal(weights, [1.])
    assert y.min() == 1 and x.shape == (1, 10) and not response.any()


def test_pair_oracle_and_delete_one():
    truth = np.array([[.2, .8], [.8, .2], [.4, .6]])
    bank = {'new': truth, 'a': np.tile([1., 0.], (3, 1)), 'b': np.tile([0., 1.], (3, 1))}
    report = model.evaluate(bank, truth, np.full(3, 1/3), np.arange(3))
    assert report['pair_loss'] == pytest.approx(.2)
    assert report['gain'] == 1 and report['deletions'] == 3


def test_nominal_channels_and_missingness():
    from scripts.citrate1130_trial import channels, extract
    keys = channels('Melbourne', 'lactate')
    assert keys[0] == 'D-Lactic acid_C12 PARENT' and keys[-1] == 'Malic acid_C13-label-4'
    assert channels('Kentucky', 'pyruvate')[0] == 'pyruvate_0'
    table = [{'Metabolite': key, '1': '1', '2': '1', '3': '1'} for key in keys]
    table[0]['1'], table[3]['2'] = None, '-2'
    valid, profile, counts = extract(table, ['1', '2', '3'], ['1', '2', '3'], keys)
    np.testing.assert_array_equal(valid, [False, False, True])
    np.testing.assert_allclose(profile, [[.25]*4 + [.2]*5])
    assert counts['missing'] == counts['negative'] == 1
    with pytest.raises(ValueError):
        extract(table + [table[0]], ['1', '2', '3'], ['1', '2', '3'], keys)


def test_group_mapping_and_explicit_controls():
    from scripts.citrate1130_trial import group
    assert group('Melbourne', 'Unlabeled control_1') is None
    assert group('Melbourne', 'Labeled Control_2') == 'Labeled Control'
    assert group('Kentucky', '13C Gln') is None
    assert group('Kentucky', '13C Glc') == '13C Glc'


def test_ablate_to_1117():
    x = np.repeat(sample(), 7, axis=0)
    x[:, 9] = np.linspace(.1, .95, len(x))
    for instrument in (True, False):
        expected = model.prior.mechanism(x, 1.7, instrument)[0]
        np.testing.assert_allclose(model.anchor(x, instrument, weight=0., addition=0., factor=1.7),
                                   expected, atol=1e-14)


def test_precursor_only_order_and_paired_filter(monkeypatch):
    from scripts import citrate1130_trial as trial
    groups = np.array(['Labeled A', 'B', 'C', 'D'])
    valid = np.array([True, True, True, False])
    other = np.array([False, True, True, True])
    y = np.eye(7)[[1, 2, 3]]
    x = np.repeat(sample()[:, :9], 3, axis=0)
    panel = {'lactate': (valid, x, {}), 'pyruvate': (other, x, {})}
    monkeypatch.setattr(trial, 'read', lambda *args: (groups, panel))
    monkeypatch.setattr(model, 'precursor_bank', lambda q, *_: {'new': q[:, :7]})
    monkeypatch.setattr(model, 'conditional_bank', lambda q, *_: {'new': q[:, :6]})
    args = ([], dict.fromkeys(trial.FRESH), None, trial.Path('.'), None)
    free, conditional, bundles = trial.predictions(*args, False)
    assert free and not conditional and not bundles
    panel['citrate'] = (np.array([True, False, True, True]), y, {})
    replay, _, bundles = trial.predictions(*args, True)
    assert free == replay
    for key in ('lactate', 'pyruvate'):
        np.testing.assert_array_equal(bundles['paired_'+key+'/Melbourne'][0][1], y[[1]])
    np.testing.assert_array_equal(bundles['primary/Melbourne'][0][1], y[[0, 1]])
