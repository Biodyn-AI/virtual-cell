import numpy as np
import pytest

from scripts import systems_cd4_shared_score as score


def test_retain_full_historical_field_and_all_anchor_controls():
    base = score.prev.prev
    old = base.old
    earlier = (score.prior.model.NAMES + old.OLDER + old.m.previous.METHODS +
               old.PUBLIC + old.m.NAMES + base.prev.m.personal.NAMES + base.prev.m.NAMES +
               base.m.LOCAL + base.m.NAMES)
    before,_,_ = score.prev.roster(earlier)
    labels,spec,groups = score.roster(earlier+score.prev.m.NAMES)
    assert len(labels)==len(spec)==len(set(labels))==27270
    assert [labels[i] for i in groups['previous'][1]]==before
    assert len(groups['full'][1])==27269
    assert len(groups['separate'][1])==26867
    assert all(134 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['individuals'][1])==134
    raw = labels.index('network915/joint')
    assert raw not in groups['raw_full'][1] and len(groups['raw_full'][1])==27269
    assert groups['raw_previous']==(raw,groups['previous'][1])
    for name in score.m.NET[:-1]:
        assert groups['raw_'+name]==(raw,[labels.index(name)])
    for name in score.m.NAMES[:-1]:
        assert groups[name]==(134,[labels.index(name)])


def test_combine_checks_seed_order_and_uses_matching_anchor():
    rng = np.random.default_rng(42)
    single = rng.random((3,13,6))
    pred = np.column_stack([single[:,:,-1].T,single.mean(0)])
    anchor = rng.random(13)
    expanded = score.combine(anchor,pred,single)
    np.testing.assert_array_equal(expanded[:,:9],pred)
    np.testing.assert_array_equal(expanded[:,9:],.6*anchor[:,None]+.4*single.mean(0))
    with pytest.raises(AssertionError):
        score.combine(anchor,pred,single[::-1])
