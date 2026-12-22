"""Cross-fitting, biological program mapping, mass balance and protected inputs."""
import numpy as np
import pytest
from scipy import sparse

from vhcell import systems_polysome_programs as model


def artificial(r=3):
    rng = np.random.default_rng(128)
    groups = np.arange(240) % 4
    raw = rng.poisson(17, size=(r, len(groups), 3)).astype(float)
    raw[:, 2, :] = 0.
    bio = rng.normal(size=(len(groups), 8))
    networks = tuple(sparse.csr_matrix(rng.integers(-1, 2, (len(groups), 5))) for _ in range(3))
    profiles = tuple(rng.normal(size=(len(groups), n)) for n in (6, 9))
    return groups, raw, bio, (*networks, *profiles)


def test_group_mean_matches_slow_signed_membership():
    g, _, _, priors = artificial()
    fit = g == 0
    signal = np.column_stack((g + .2, np.arange(len(g))))
    m = priors[0].toarray()
    coeff = []
    for j in range(m.shape[1]):
        total = sum(m[i, j] ** 2 for i in np.flatnonzero(fit))
        coeff.append(sum(m[i, j] * signal[i] for i in np.flatnonzero(fit)) / (total + 5.))
    expected = m[~fit] @ np.asarray(coeff)
    np.testing.assert_allclose(model.project(priors[0], fit, ~fit, signal), expected)


def test_public_projection_matches_direct_ridge():
    g, _, _, priors = artificial()
    fit = g != 3
    x = priors[4]
    y = np.arange(len(g))[:, None]
    beta = np.linalg.solve(x[fit].T @ x[fit] + 1500 * np.eye(x.shape[1]), x[fit].T @ y[fit])
    np.testing.assert_allclose(model.project(x, fit, ~fit, y), x[~fit] @ beta)


def test_crossfitted_programs_exclude_self_and_outer():
    groups, raw, _, priors = artificial()
    d = raw[:, :, 2].T - raw[:, :, 0].T
    fixed = model.programs(d, groups, 1, priors)
    d[groups == 1] = -1.e6
    np.testing.assert_array_equal(fixed, model.programs(d, groups, 1, priors))
    d[groups == 2] += 500
    other = model.programs(d, groups, 1, priors)
    np.testing.assert_array_equal(fixed[groups == 2], other[groups == 2])
    assert np.abs(fixed[groups == 1] - other[groups == 1]).max() > .01


def test_shuffling_stays_within_groups_and_preserves_gene_correspondence():
    g, _, _, priors = artificial()
    shuffled = model.shuffle(priors, g)
    assert not np.array_equal(priors[-1], shuffled[-1])
    for j in range(len(g)):
        source = np.flatnonzero(priors[-1][:, 0] == shuffled[-1][j, 0]).item()
        assert g[source] == g[j]
        np.testing.assert_equal(priors[0][source].toarray(), shuffled[0][j].toarray())
    np.testing.assert_equal(model.shuffle(priors, g)[-1], shuffled[-1])


def test_transport_exact_count_change_and_stability():
    t = np.array([3., 1., 8., 2.])
    p = np.array([2., 4., 7., 2.])
    d = np.array([.8, .2, -.5, .0])
    factor = ((1 + 2**t) * 2**d - 1) / (2**t)
    expected = np.log2((1 + 2**p * factor) / (1 + 2**p))
    np.testing.assert_allclose(model.transport(t, p, d), expected, atol=1e-14)
    np.testing.assert_allclose(model.transport(t, t, d), d, atol=1e-14)
    extreme = np.array([-12., 13., .01, 0.])
    corrected = model.transport(t * 0, p, extreme)
    assert np.isfinite(corrected).all()
    assert np.all(np.abs(corrected - extreme) <= .5 * np.abs(extreme) + 1.e-14)


@pytest.mark.parametrize('r,q', [(2, .1), (3, 1.)])
def test_hidden_query_rotations_do_not_enter_method_or_ablation(r, q):
    groups, visible, bio, priors = artificial(r)
    first = model.fold(visible, groups, 2, q, bio, priors)
    visible[1:, groups == 2] *= 10000
    second = model.fold(visible, groups, 2, q, bio, priors)
    assert first.shape == ((groups == 2).sum(), r, len(model.METHODS))
    assert np.isfinite(first).all()
    np.testing.assert_allclose(first[:, 0], second[:, 0], atol=1e-13, rtol=0.)
    assert np.max(np.abs(first[:, 1] - second[:, 1])) > .01
    named = dict(zip(model.METHODS, np.moveaxis(first, -1, 0), strict=True))
    np.testing.assert_allclose(named[model.NOMINEE],
                               .5 * (named['program_raw'] + named['program_transport']))
    np.testing.assert_allclose(named['program_raw'], .25 * named['program_ridge'] +
                               .375 * (named['program_mean'] + named['program_median']))


def test_feature_ablation_and_wrong_axis():
    groups, visible, bio, priors = artificial(2)
    a = model.fold(visible, groups, 1, .1, bio, priors)
    b = model.fold(visible, groups, 1, .1, bio, model.shuffle(priors, groups))
    np.testing.assert_array_equal(a[:, :, model.METHODS.index('no_programs')],
                                  b[:, :, model.METHODS.index('no_programs')])
    with pytest.raises(ValueError):
        model.fold(visible, groups, 1, .1, bio, (*priors[:4], priors[4][1:]))


def test_streamed_field_and_paired_uncertainty_match_scalar_predictions():
    from scripts import systems_polysome_programs as trial
    rng = np.random.default_rng(38)
    count = len(trial.LABELS)
    chrom = np.arange(60) % 6
    truth = rng.normal(size=(60, 2))
    predictions = rng.normal(size=(*truth.shape, count))
    ref = truth.copy() + 1.e-5
    report = trial.assess(trial.LABELS, model.NOMINEE, predictions, truth, ref, chrom)
    labels, bank, _ = trial.old.mixtures(trial.LABELS, predictions)
    error = np.abs(bank - truth[..., None]).mean(1)
    assert list(report['mae']) == [*labels, 'reference']
    assert len(labels) == count + 3 * count * (count - 1) // 2
    np.testing.assert_allclose(list(report['mae'].values())[:-1], error.mean(0))
    nom = labels.index(model.NOMINEE)
    separate = [i for i, label in enumerate(labels) if model.NOMINEE not in label]
    winner = separate[np.argmin(error.mean(0)[separate])]
    assert report['comparisons']['separate']['best'] == labels[winner]
    assert report['comparisons']['all']['best'] != 'reference'
    weights = np.random.default_rng(830).multinomial(6, np.ones(6)/6, size=16384)
    boot = weights @ np.stack([error[chrom == k].mean(0) for k in range(6)]) / 6
    gains = 100 * (1 - boot[:, nom] / boot[:, separate].min(1))
    low, high = np.quantile(gains, [.00625, .99375])
    actual = report['comparisons']['separate']
    assert actual['lower'] == pytest.approx(low)
    assert actual['upper'] == pytest.approx(high)
    assert len(actual['omissions']) == 6
    for i in range(6):
        avg = error[chrom != i].mean(0)
        assert actual['omissions'][str(i)] == pytest.approx(100 * (1 - avg[nom] / avg[separate].min()))


def test_rejects_repeated_and_incomplete_methods():
    from scripts import systems_polysome_programs as trial
    truth = np.ones((100, 2))
    predictions = np.zeros((100, 2, len(trial.LABELS)))
    for labels in [trial.LABELS[1:], [trial.LABELS[1], *trial.LABELS[1:]]]:
        with pytest.raises(ValueError):
            trial.assess(labels, model.NOMINEE, predictions, truth, truth, np.arange(100) % 4)
