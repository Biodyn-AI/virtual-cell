import numpy as np
from scipy.stats import rankdata

from scripts.repeat_five_stack import METHODS, design, expand, moment, fits, project_all


def packets(seed=39):
    rng = np.random.default_rng(seed)
    names = ('constant', 'direct', 'forest_8', 'extra_8', 'direct_kernel')
    forecasts = [rng.random((len(names), n, 6)) for n in (15, 21, 12)]
    for p in forecasts:
        p[0] = .5
    measured = rng.integers(0, 3, (3, 128, 6))
    targets = [rng.random((p.shape[1], 6)) for p in forecasts]
    return forecasts, names, measured, targets


def test_disagreement_summaries_do_not_weight_by_cells():
    forecasts, names, measured, _ = packets()
    measured[0, :, 0] = 4
    features, summary = design(forecasts, names, measured)
    assert summary.shape == (3, 6, 5)
    assert summary[0, 0, 0] == 1.
    diffs = np.array([np.mean((p[1]-p[2:].mean(0))**2, 0) for p in forecasts])
    for i, p in enumerate(forecasts):
        ranks = (rankdata(measured[i], axis=0)-.5)/128
        np.testing.assert_allclose(summary[i, :, 0], 1-12*ranks.var(0))
        np.testing.assert_allclose(summary[i, :, 1], 6*p[1].std(0))
        np.testing.assert_allclose(summary[i, :, 2], 10*np.sqrt(diffs[i]))
        np.testing.assert_allclose(summary[i, :, 3], 10*np.sqrt(diffs.mean(0)))
        np.testing.assert_allclose(summary[i, :, 4], 10*np.sqrt(diffs.mean()))
        np.testing.assert_allclose(features[i], (p[1:]-.5).transpose(1, 2, 0))
        x = expand(features[i], summary[i])
        np.testing.assert_allclose(x[:, :, 8:12], features[i]*summary[i, :, 1:2])


def cohort(seed):
    forecasts, names, measured, targets = packets(seed)
    features, summary = design(forecasts, names, measured)
    return [expand(x,s) for x,s in zip(features,summary,strict=True)], targets


def test_person_weighted_loss_and_held_laboratory_invariance():
    grams = {}
    rows = []
    rng = np.random.default_rng(42)
    for k in range(4):
        xs, targets = cohort(k)
        matrices = [moment(x,y) for x,y in zip(xs,targets,strict=True)]
        grams[k] = np.mean(matrices, axis=0)
        if k != 2:
            for x,y in zip(xs,targets,strict=True):
                rows.append(np.column_stack([x.reshape(-1,24), y.ravel()-.5])/np.sqrt(y.size*9))
    weights = fits(grams, exclude=2)
    assert tuple(weights) == METHODS and len(METHODS) == 7
    a = np.vstack(rows)
    penalty = np.diag(np.sqrt([.00001]*4+[.0003]*20))
    direct = np.linalg.lstsq(np.vstack([a[:,:-1],penalty]),
                             np.r_[a[:,-1],np.zeros(24)], rcond=None)[0]
    np.testing.assert_allclose(weights['stack'], direct, atol=2e-10)
    grams[2][:] = rng.normal(size=grams[2].shape)
    other = fits(grams, exclude=2)
    grams[2][:] = np.nan
    missing = fits(grams, exclude=2)
    for key in METHODS:
        np.testing.assert_array_equal(weights[key], other[key])
        np.testing.assert_array_equal(weights[key], missing[key])


def test_ablations_convex_optimality_and_projected_predictions():
    xs, targets = cohort(76)
    gram = np.mean([moment(x,y) for x,y in zip(xs,targets,strict=True)], axis=0)
    weights = fits({'a':gram})
    for key, width in [('ordinary',4),('no_disagreement',12),('no_lab',16),('convex',4)]:
        assert not weights[key][width:].any()
    w = weights['convex'][:4]
    assert w.min() >= -1e-12 and w.sum() <= 1+1e-12
    direction = gram[:4,:4] @ w - gram[:4,-1] + .00001*(w+w.sum()-1)
    assert w @ direction-min(0.,direction.min()) < 2e-10
    for x in xs:
        out = project_all(x, weights)
        assert tuple(out) == METHODS
        for estimate in out.values():
            assert estimate.min() >= 0. and estimate.max() <= 1.
            np.testing.assert_allclose(estimate.mean(0),.5,atol=2e-14)
