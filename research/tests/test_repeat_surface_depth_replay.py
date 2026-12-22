"""Family 209 synthetic checks. Both nominees must face the other model's mixtures."""
from itertools import combinations
import numpy as np
import pytest

from scripts.repeat_surface_depth_replay import (
    ALPHA, PREVIOUS, PROPOSAL, all_scores, contest, statistics,
)


def test_pooled_scores_retrieve_two_distinct_contests():
    rng = np.random.default_rng(42)
    grid = np.array([0,2,7,30])
    y = np.array([[0,1],[7,10],[30,40]])
    names = ['a',PREVIOUS,'b','c',PROPOSAL]
    forecasts = np.sort(rng.random((5,3,2,3)),axis=-1).astype('float32')
    raw = all_scores([forecasts[:3],forecasts[3:]],y,grid)
    truth = y[...,None]<=grid[:-1]
    for nominee in (PROPOSAL,PREVIOUS):
        competitors = [i for i in range(len(names)) if names[i]!=nominee]
        labels,indices = contest(names,nominee)
        assert labels == ([names[i] for i in competitors]
                         +[names[i]+'+'+names[j] for i,j in combinations(competitors,2)]
                         +[nominee])
        f = forecasts.astype(float)
        explicit = [f[i] for i in competitors]+[(f[i]+f[j])/2 for i,j in combinations(competitors,2)]
        explicit.append(f[names.index(nominee)])
        losses = [(((v-truth)**2) @ np.diff(np.log1p(grid))).mean() for v in explicit]
        np.testing.assert_allclose(raw[indices],losses,atol=1e-13,rtol=0)


def test_every_eligible_rival_is_present_once():
    names = [f'base{i}' for i in range(64)]+[PREVIOUS]+[f'extra{i}' for i in range(30)]+[PROPOSAL]
    for nominee in (PROPOSAL,PREVIOUS):
        labels,indices = contest(names,nominee)
        assert len(set(labels))==len(set(indices))==4561
        assert labels[-1]==nominee and all(nominee not in k for k in labels[:-1])
    with pytest.raises(ValueError):
        contest(names+[PREVIOUS],PROPOSAL)


def test_209_reselection_and_donor_omissions_match_explicit_draws():
    s = np.array([[.4,.2,.3],[.1,.7,.3],[.3,.1,.3]])
    draws = 2048
    counts = np.random.default_rng(209).multinomial(3,[1/3]*3,draws)
    indices = np.repeat(np.tile(np.arange(3),draws),counts.ravel()).reshape(draws,3)
    sample = s[indices].mean(1)
    delta = sample[:,:-1].min(1)-sample[:,-1]
    stats = statistics(s,['left','right','nominee'],draws)
    assert stats['seed']==209 and stats['serial_alpha']==ALPHA==.05/(209*210)
    assert stats['winner']=='left' and stats['rank']==2
    np.testing.assert_allclose(stats['interval97_5'],np.quantile(delta,[.0125,.9875]),atol=1e-14)
    np.testing.assert_allclose(stats['leave_one_gain'],[-.1,-.15,-.05],atol=1e-14)
