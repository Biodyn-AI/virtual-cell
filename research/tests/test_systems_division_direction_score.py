import numpy as np
from scripts import systems_division_direction_score as scoring


def test_keep_prior_entries_and_exclude_new_nominee_pairs():
    names = [f'm{i}' for i in range(537)]+['horizons_joint',*scoring.m.NAMES[:-1]]
    previous = ['m1','m3','m1+m3']
    labels,groups = scoring.extend(names,previous,{'public':[0,1]})
    assert len(labels)==150426 and not any('direction_joint' in k for k in labels)
    assert np.asarray(labels)[groups['history1035']].tolist()==previous+['horizons_joint']
    assert len(groups['refits'])==3 and labels[groups['refits'][-1]]=='direction_even+direction_odd'


def test_history_contains_every_old_pair_but_no_new_one():
    import itertools
    prefix=[f'a{i}' for i in range(537)]
    labels=prefix+[a+'+'+b for a,b in itertools.combinations(prefix,2)]
    roster,groups=scoring.extend(prefix+['horizons_joint',*scoring.m.NAMES[:-1]],
                                 labels,{'public':[21,25]})
    assert np.asarray(roster)[groups['history1035']].tolist()==labels+['horizons_joint']
    assert len(groups['history1035'])==144454
    assert np.asarray(roster)[groups['public']].tolist()==['a21','a25']

