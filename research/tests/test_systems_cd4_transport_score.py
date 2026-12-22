from scripts import systems_cd4_transport_score as score


def test_comparison_sets_are_complete_before_removing_numerical_copies():
    names = score.prior.model.NAMES + score.OLDER + score.m.previous.METHODS
    labels,spec,groups = score.roster(names)
    total = sum([len(names),6,len(score.m.NAMES)])
    count = lambda n: n+3*n*(n-1)//2
    assert len(labels)==len(spec)==len(set(labels))==count(total)
    assert len(groups['previous'][1])==2147
    assert len(groups['separate'][1])==count(total-1)
    assert len(groups['full'][1])==count(total)-1
    assert len(groups['public'][1])==count(12)
    assert len(groups['conventional_public'][1])==count(26)
    assert len(groups['eight_public'][1])==count(6)
    assert len(groups['eight_full'][1])==count(total)-1
    assert all(total-1 not in spec[j][:2] for j in groups['separate'][1])
    assert groups['tabicl_change'][0]==labels.index('tabicl8_adjusted')
    assert labels[groups['dpt_change'][1][0]]=='dpt_adjusted'
    assert all(groups[k][0]==labels.index('transport900') for k in ['full','public','previous'])
