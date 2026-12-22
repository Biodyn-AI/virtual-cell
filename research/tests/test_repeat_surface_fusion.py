import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.repeat_surface_fusion import combine, error_gram, simplex
from scripts.repeat_surface_score import GRID, WIDTHS, pair_indices, loss_table


def test_gram_scores_arbitrary_distribution_and_all_held_out_pairs():
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((5, 11, 7, len(WIDTHS))), axis=-1)
    y = rng.integers(0, 100, size=(11, 7))
    weights = np.array([.1, .2, .5, .15, .05])
    prediction = combine(cdf, weights)
    naive = np.mean(((prediction - (y[..., None] <= GRID[:-1]))**2) @ WIDTHS)
    gram = error_gram(cdf, y)
    np.testing.assert_allclose(weights @ gram.mean(0) @ weights, naive)
    i, j = pair_indices(len(cdf))
    profile = gram.mean(0)
    scores = np.diag(profile)
    pairs = (scores[i] + scores[j] + 2 * profile[i, j]) / 4.
    np.testing.assert_allclose(np.r_[scores, pairs], loss_table(cdf, y))


def test_simplex_fits_two_complementary_predictions_without_extrapolation():
    gram = np.array([[.25, -.25], [-.25, .25]])
    np.testing.assert_allclose(simplex(gram), [.5, .5], atol=1e-6)
    perfect = np.diag([0., .1, .2])
    np.testing.assert_allclose(simplex(perfect), [1., 0., 0.], atol=1e-5)


def test_monotone_projection_respects_log_bin_widths_and_endpoints():
    from scripts.repeat_surface_fusion import project
    cdf = np.full((2, 1, len(WIDTHS)), .8)
    cdf[0, 0, :2] = [.7, .1]
    cdf[1, 0, 0] = -.1
    cdf[1, 0, -1] = 1.1
    corrected = project(cdf)
    np.testing.assert_allclose(corrected[0, 0, :2], np.average([.7,.1], weights=WIDTHS[:2]))
    assert corrected[1, 0, 0] == 0 and corrected[1, 0, -1] == 1
    assert (np.diff(corrected) >= 0).all()


def test_fixed_coefficients_use_no_held_labels_and_match_naive_residual_fit():
    from scripts.repeat_surface_fusion import design, moments, fit_residual, predict, project, INPUTS
    rng = np.random.default_rng(42)
    cdf = {k:np.sort(rng.random((8, 7, len(WIDTHS))), axis=-1) for k in INPUTS}
    x = rng.integers(0, 25, size=(8,20))
    y = rng.integers(0, 25, size=(8,7))
    baseline, columns = design(cdf, x)
    names, gram = moments(baseline, columns, y)
    w = fit_residual(names, gram, .005)
    matrix = np.stack(list(columns.values())).reshape(len(names), -1).T
    truth = ((y[...,None] <= GRID[:-1])-baseline).ravel()
    scale = np.sqrt(np.tile(WIDTHS, y.size)/y.size)
    target = np.r_[truth*scale, np.zeros(len(names))]
    regularized = np.vstack((matrix*scale[:,None], np.eye(len(names))*np.sqrt(.005)))
    naive = np.linalg.lstsq(regularized, target, rcond=None)[0]
    np.testing.assert_allclose([w[n] for n in names], naive, atol=1e-7)
    expected = project(baseline+(matrix @ naive).reshape(baseline.shape))
    np.testing.assert_allclose(predict(cdf, x, w), expected, atol=1e-7)


def test_family_intervals_match_reference_bootstrap_and_are_conditional_on_fits():
    from scripts.repeat_surface_fusion_score import evaluate
    from scripts.repeat_surface_score import envelope
    rng = np.random.default_rng(42)
    alternatives = rng.uniform(.25, .6, size=(11,4))
    rivals = rng.uniform(.25, .6, size=(11,9))
    names = [str(n) for n in range(13)]
    reports = evaluate(alternatives, names[:4], rivals, names[4:], 2048)
    for i, method in enumerate(names[:4]):
        exact = envelope(np.c_[alternatives[:,i], rivals], [method]+names[4:], 0, draws=2048)
        assert reports[method]["winner"] == exact["winner"]
        np.testing.assert_allclose(reports[method]["interval95"], exact["interval95"])
        np.testing.assert_allclose(reports[method]["interval99_375"], exact["interval99_375"])


def test_lean_predictor_uses_seven_methods_and_is_equivariant_to_query_order():
    from scripts.repeat_surface_fusion import predict
    from scripts.repeat_surface_fusion_lean import REQUIRED, COMPACT
    assert len(REQUIRED) == 7 and len(COMPACT) == 15
    rng = np.random.default_rng(42)
    cdf = {k:np.sort(rng.random((8, 7, len(WIDTHS))), axis=-1) for k in REQUIRED}
    x = rng.integers(0, 25, size=(8,20))
    weights = dict.fromkeys(COMPACT, .1)
    values = predict(cdf, x, weights)
    shuffled = predict({k:a[::-1] for k, a in cdf.items()}, x[::-1], weights)
    np.testing.assert_allclose(values, shuffled[::-1], atol=1e-10)


def test_source_refit_bound_matches_naive_repeated_training_and_projection():
    from scripts.repeat_surface_fusion import project, moments
    from scripts.repeat_surface_fusion_score import refit_losses
    rng = np.random.default_rng(42)
    stats = []
    for _ in range(3):
        baseline = np.sort(rng.random((8, 7, len(WIDTHS))), axis=-1)
        column = rng.normal(size=baseline.shape)
        counts = rng.integers(0, 100, size=(8,7))
        _, gram = moments(baseline, {"one":column}, counts)
        stats.append(gram)
    source = np.stack(stats[:2])
    target = np.stack(stats[2:])
    draw = np.array([[2,0],[1,1],[0,2]])
    unprojected = refit_losses(source, target, draw, np.ones((3,1)), .001)
    for expected, freq in zip(unprojected, draw):
        train = np.average(source, weights=freq, axis=0)
        coefficient = train[0,1]/(train[0,0]+.001)
        forecast = baseline + coefficient*column
        outcome = counts[..., None] <= GRID[:-1]
        np.testing.assert_allclose(expected, np.mean(((forecast-outcome)**2) @ WIDTHS))
        assert np.mean(((project(forecast)-outcome)**2) @ WIDTHS) <= expected + 1e-10
