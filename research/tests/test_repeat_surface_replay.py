"""Synthetic distributions only. No evaluation, model or data imports."""
import itertools

import numpy as np
import pytest

from scripts.repeat_surface_replay import integrate, resample


def test_cdf_distance_scores_match_explicit_predictions_with_overflow_and_ties():
    rng = np.random.default_rng(66)
    grid = np.array([0,1,3,7,30])
    y = np.array([[0,1],[3,30],[2,50]])
    cdf = np.sort(rng.random((5,3,2,4)), axis=-1).astype('float32')
    actual = integrate(cdf,y,grid,1)
    original = list(cdf.astype(float))
    explicit = original + [(original[a]+original[b])/2 for a,b in itertools.combinations([0,2,3,4],2)]
    expected = []
    for forecast in explicit:
        observed = y[...,None] <= grid[:-1]
        loss = np.sum((forecast-observed)**2 * np.diff(np.log1p(grid)),axis=-1)
        expected.append(loss.mean(0))
    np.testing.assert_allclose(actual,np.asarray(expected).T,atol=1e-14)


def test_paired_resampling_reselects_winner_and_rejects_fixed_rival_intervals():
    # The runner-up on the full sample wins in some resampled cohorts.
    errors = np.array([[.4,.3,.2],[.1,.3,.7],[.3,.3,.1]])
    names = ['left','model','right']
    draws = 2048
    counts = np.random.default_rng(201).multinomial(3,[1/3]*3,draws)
    complete = np.repeat(np.arange(3)[None,:],draws,axis=0)
    indices = np.repeat(complete.ravel(),counts.ravel()).reshape(draws,3)
    sample = errors[indices].mean(1)
    rival = sample[:,[0,2]].min(1)
    delta = rival-sample[:,1]
    result = resample(errors,names,1,draws)
    assert result['winner']=='left' and result['rank']==2
    np.testing.assert_allclose(result['interval95'], np.percentile(delta,[2.5,97.5]),atol=1e-14)
    np.testing.assert_allclose(result['percent_uncertainty']['interval99_375'],
                               np.percentile(100*delta/rival,[.3125,99.6875]),atol=1e-12)
    assert result['interval95'][1] < np.percentile(sample[:,0]-sample[:,1],97.5)


def test_mislabeled_winner_and_changed_score_are_rejected():
    from scripts.repeat_surface_replay import check
    with pytest.raises(ValueError,match='winner'):
        check({'winner':'a'}, {'winner':'b'})
    with pytest.raises(AssertionError):
        check({'scores':np.array([[.2,.3]])}, {'scores':[[.2,.31]]})
