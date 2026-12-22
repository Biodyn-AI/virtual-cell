from scripts import systems_pause_score as s


def test_new_rivals_are_nominated_once_and_use_the_correct_inputs():
    bank = [f'old{i}' for i in range(87)]+['source']+[f'731.m{i}' for i in range(15)]+['726.coupled']
    labels = bank+list(s.EXTRA)
    names,spec = s.build_field(labels)
    groups = s.groups(labels,spec)[s.NOMINEE]
    allowed = set(labels[:87]+labels[88:103]+list(s.EXTRA)[1:])
    assert len(allowed)==108
    for tag in ('direct','direct_single','field','historical','controls'):
        assert all(s.NOMINEE not in names[i] for i in groups[tag])
    for i in groups['direct']:
        a,b,_ = spec[i]
        assert labels[a] in allowed and labels[b] in allowed
    assert len(groups['direct_single'])==108
    assert len(groups['direct'])==108+3*108*107//2
    assert len(groups['controls'])==102+3*102*101//2
    assert len(groups['historical'])==len(s.build_field(bank)[0])
    assert len(groups['field'])+len(groups['own_pairs'])+1==len(names)


def test_primary_test_requires_all_four_and_separates_attribution():
    positive = dict(lower_97_5=1.e-7,omissions=[.001])
    records = {key:{k:dict(positive) for k in ['direct',*s.ABLATIONS]} for key in s.PRIMARY}
    assert s.decision(records)==(True,True)
    panel = records[s.PRIMARY[-1]]
    panel['1022.instant']['lower_97_5'] = -1.e-7
    assert s.decision(records)==(True,False)
    panel['direct']['omissions'] = [-.1]
    assert s.decision(records)==(False,False)
