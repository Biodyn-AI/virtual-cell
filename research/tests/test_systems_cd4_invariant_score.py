from scripts import systems_cd4_invariant_score as score


def test_all_earlier_scores_and_designated_comparisons_retained():
    old = score.old
    earlier = score.prior.model.NAMES + old.OLDER + old.m.previous.METHODS
    past = earlier+old.PUBLIC+old.m.NAMES
    before,_,_ = score.personal.roster(past)
    labels,spec,groups = score.roster(past+score.m.personal.NAMES)
    assert len(labels)==len(spec)==len(set(labels))==15251
    assert len(groups['previous'][1])==len(before)==9322
    assert [labels[i] for i in groups['previous'][1]]==before
    assert len(groups['separate'][1])==14950
    assert all(100 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['full'][1])==15250
    assert len(groups['conventional_public'][1])==1001
    assert len(groups['public'][1])==210
    assert labels[groups['relative_change'][0]]=='relative904'
    for mode in ('relative','ordinal'):
        net = score.m.NET[mode][-1]
        for key in ('full','previous','conventional','shared','regression','displaced','change'):
            assert labels[groups[mode+'_neural_'+key][0]]==net
    assert all(groups[k][0]==labels.index('invariant904') for k in ['full','public','previous','personal903'])
    assert len(groups)==50
