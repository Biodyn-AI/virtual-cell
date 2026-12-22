"""Make sure site omission is honest and the weighted comparison uses the right endpoint."""
import numpy as np
import pytest

from scripts.repeat_sparse_fit import estimate, summary


def test_excluded_coefficients_do_not_use_the_held_site():
    rng = np.random.default_rng(42)
    groups = {}
    for site in ('Newcastle','MGB'):
        x = rng.normal(size=(5,6,2,20))
        groups[site] = x@x.swapaxes(-1,-2)
    first = estimate(['bias'],groups)
    groups['MGB'] *= 10
    second = estimate(['bias'],groups)
    assert first['omitted']['MGB']==second['omitted']['MGB']
    assert first['deploy']!=second['deploy']
    with pytest.raises(ValueError):
        estimate(['bias'],{'MGB':groups['MGB']})


def test_weighted_rival_can_win_over_both_single_models():
    names = ['observed','distilled','student','small_mean','starting','sparse']
    # Constant CDFs for five competitors and the calibration prediction.
    scalar = np.array([-.10,.30,.14,.27,.12,.02])
    truth = scalar**2+.20
    i,j = np.triu_indices(5,1)
    midpoint = ((scalar[i]+scalar[j])/2)**2+.20
    losses = np.tile(np.r_[truth[:-1],midpoint,truth[-1]],(6,1))
    report = summary(names,losses,128)
    assert report['primary']['winner']=='75:observed+distilled'
    assert report['primary']['percent']<0
    assert report['ablation']['starting']['percent']>0
    assert report['ablation']['distillation']['percent']<0
    assert len(report['primary']['every_fixed_rival'])==35
