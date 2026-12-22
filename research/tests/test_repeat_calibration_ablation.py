"""Refit counterparts on the other sites. Compare only unprojected held-site scores."""
import numpy as np
import pytest

from scripts.repeat_calibration_ablation import ablate, compare


def test_retraining_uses_remaining_columns_and_excludes_site():
    names = ['bias','visible','thinning']
    groups = {}
    for j,key in enumerate(('A','B','C','D')):
        cov = np.eye(4)
        cov[0,1] = cov[1,0] = .45
        cov[:-1,-1] = cov[-1,:-1] = [.15,.3,.2+j*.01]
        groups[key] = np.tile(cov,(3,7,1,1))
    first = ablate(names,groups,'A')
    assert set(first['full'])==set(names)
    assert 'visible' not in first['no_neighbors']
    assert 'thinning' not in first['no_thinning']
    assert 'bias' not in first['no_residual']
    assert first['no_neighbors']['bias'][1]!=first['full']['bias'][1]
    groups['A'][...,-1,1] += .2
    assert ablate(names,groups,'A')==first
    assert ablate(names,groups,'B')!=first
    with pytest.raises(ValueError):
        ablate(names,groups,'missing')


def test_pairing_preserves_the_sign_and_separate_targets():
    losses = np.full((5,7),.6)
    alternative = losses.copy()
    alternative[:,3] = 1.3
    summary = compare(losses,alternative)
    assert summary['all']['gain']==pytest.approx(.1)
    assert summary['all']['percent']==pytest.approx(100/7)
    assert summary['CD19']['gain']==pytest.approx(.7)
    assert summary['CD19']['interval97_5']==pytest.approx([.7,.7])
    assert summary['CD4']['gain']==pytest.approx(0.)
