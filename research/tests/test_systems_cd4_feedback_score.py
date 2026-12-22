from scripts import systems_cd4_feedback_score as score


def test_retain_all_estimates_and_add_one_family():
    before = score.earlier
    base = before.prev.prev
    old = base.old
    names = (score.prior.model.NAMES + old.OLDER + old.m.previous.METHODS +
             old.PUBLIC + old.m.NAMES + base.prev.m.personal.NAMES + base.prev.m.NAMES +
             base.m.LOCAL + base.m.NAMES + before.prev.m.NAMES + before.shared.m.NAMES)
    previous,_,_ = before.roster(names)
    labels,spec,groups = score.roster(names+before.m.NAMES)
    assert len(labels)==len(spec)==len(set(labels))==33227
    assert [labels[i] for i in groups['previous'][1]]==previous
    assert len(groups['full'][1])==33226
    assert len(groups['separate'][1])==32782
    assert all(148 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['individuals'][1])==148
    assert len(groups['conventional_public'][1])==1001
    for name in score.m.NAMES[:-1]+['shared916','conditional914','reliable920','dependence910']:
        assert groups[name]==(148,[labels.index(name)])
