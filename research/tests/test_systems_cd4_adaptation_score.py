from scripts import systems_cd4_adaptation_score as score


def test_registration_covers_two_nominees_and_all_existing_pairs():
    m = score.m
    earlier = score.old
    past = (score.prior.model.NAMES + earlier.OLDER + earlier.m.previous.METHODS +
            earlier.PUBLIC + earlier.m.NAMES + score.prev.m.personal.NAMES + score.prev.m.NAMES)
    before,_,_ = score.prev.roster(past[:-22])
    labels,spec,groups = score.roster(past)
    assert len(labels)==len(spec)==len(set(labels))==19097
    assert len(groups)==42
    for prefix,name in [('',m.NAMES[-1]),('local:',m.LOCAL[-1])]:
        target = labels.index(name)
        assert [labels[i] for i in groups[prefix+'previous'][1]]==before
        assert groups[prefix+'full'][0]==target
        assert len(groups[prefix+'full'][1])==19096
        assert len(groups[prefix+'separate'][1])==18760
        assert all(target not in spec[j][:2] for j in groups[prefix+'separate'][1])
        assert len(groups[prefix+'individuals'][1])==112
        assert len(groups[prefix+'public'][1])==210
        assert len(groups[prefix+'conventional_public'][1])==1001
        for other in m.NAMES+m.LOCAL:
            if other!=name:
                assert groups[prefix+other]==(target,[labels.index(other)])
