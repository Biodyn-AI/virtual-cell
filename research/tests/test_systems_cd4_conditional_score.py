from scripts import systems_cd4_conditional_score as score


def test_all_comparisons_and_full_incumbent_membership():
    base = score.prev
    old = base.old
    past = (score.prior.model.NAMES + old.OLDER + old.m.previous.METHODS +
            old.PUBLIC + old.m.NAMES + base.prev.m.personal.NAMES + base.prev.m.NAMES)
    before,_,_ = base.roster(past)
    labels,spec,groups = score.roster(past+base.m.LOCAL+base.m.NAMES)
    assert len(labels)==len(spec)==len(set(labels))==21540
    assert len(groups)==30
    assert [labels[i] for i in groups['previous'][1]]==before
    assert len(groups['full'][1])==21539
    assert len(groups['separate'][1])==21182
    assert all(119 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['individuals'][1])==119
    for new,old in zip(score.m.NAMES,base.m.NAMES,strict=True):
        assert groups[old]==(119,[labels.index(old)])
        if new!=score.m.NAMES[-1]:
            assert groups['change/'+new]==(labels.index(new),[labels.index(old)])
