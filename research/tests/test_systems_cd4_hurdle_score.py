import numpy as np
import pytest
from scripts import systems_cd4_hurdle_score as score


def test_retain_entire_feedback_field_and_check_raw_comparisons():
    before = score.earlier.earlier
    base = before.prev.prev
    old = base.old
    names = (score.prior.model.NAMES + old.OLDER + old.m.previous.METHODS +
             old.PUBLIC + old.m.NAMES + base.prev.m.personal.NAMES + base.prev.m.NAMES +
             base.m.LOCAL + base.m.NAMES + before.prev.m.NAMES + before.shared.m.NAMES +
             before.m.NAMES)
    previous,_,_ = score.earlier.roster(names)
    labels,spec,groups = score.roster(names+score.feedback.NAMES)
    assert len(labels)==len(spec)==len(set(labels))==40262
    assert [labels[i] for i in groups['previous'][1]]==previous
    assert len(groups['full'][1])==40261
    assert len(groups['separate'][1])==39772
    assert all(163 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['individuals'][1])==163
    assert len(groups['conventional_public'][1])==1001
    for name in score.NAMES[:-1]+['shared916','reliable920','feedback924']:
        assert groups[name]==(163,[labels.index(name)])
    raw = labels.index('ordinal926/full')
    assert raw not in groups['raw_full'][1] and len(groups['raw_full'][1])==40261
    assert groups['raw_direct']==(raw,[labels.index('ordinal926/direct')])


def test_one_prediction_channel_at_a_time():
    rng = np.random.default_rng(42)
    raw = rng.uniform(size=(25,7))
    baseline = rng.uniform(size=(25,12))
    assert score.append(baseline,raw,'absent') is baseline
    for i,mode in enumerate(score.MODES[1:],start=2):
        new = score.append(baseline,raw,mode)
        np.testing.assert_equal(new[:,:-1],baseline)
        np.testing.assert_equal(new[:,-1],raw[:,i]-.5)
    with pytest.raises(ValueError):
        score.learn({},*score.previous.split(1),{'Miami':np.zeros(1)})
