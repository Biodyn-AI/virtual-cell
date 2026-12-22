import numpy as np
import pytest
from scripts import systems_cd4_personal_score as score


def test_new_benchmark_preserves_every_previous_pair_and_neural_comparison():
    old = score.old
    earlier = score.prior.model.NAMES + old.OLDER + old.m.previous.METHODS
    before,_,_ = old.roster(earlier)
    labels,spec,groups = score.roster(earlier+old.PUBLIC+old.m.NAMES)
    count = lambda n:n+3*n*(n-1)//2
    assert len(labels)==len(spec)==len(set(labels))==count(79)
    assert len(groups['previous'][1])==len(before)==count(68)
    assert [labels[i] for i in groups['previous'][1]]==before
    assert len(groups['separate'][1])==count(78)
    assert all(78 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['full'][1])==len(groups['neural_full'][1])==count(79)-1
    assert len(groups['conventional_public'][1])==count(26)
    assert len(groups['public'][1])==count(12)
    assert all(labels[j]=='neural903/full' for k,(j,r) in groups.items() if k.startswith('neural_'))
    assert labels[groups['neural_regression'][1][0]]=='neural903/regression'
    assert all(groups[k][0]==labels.index('personal903') for k in ['full','public','previous'])


def test_same_weight_on_all_controls_and_reject_swapped_neural_means():
    rng = np.random.default_rng(16)
    single = rng.random((3,7,4))
    neural = np.column_stack([single[:,:,2].T,single.mean(0)[:,[0,1,3,2]]])
    anchor = rng.random(7)
    combined = score.combine(anchor,neural,single)
    np.testing.assert_allclose(combined[:,-4:],.6*anchor[:,None]+.4*neural[:,-4:])
    np.testing.assert_allclose(combined[:,:7],neural)
    with pytest.raises(AssertionError):
        score.combine(anchor,neural[:,::-1],single)
