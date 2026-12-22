import numpy as np
from scripts import systems_division_inheritance_score as scoring


def test_keep_prior_entries_and_exclude_new_nominee_pairs():
    names = [f'm{i}' for i in range(504)]+['paths_joint',*scoring.m.NAMES[:-1]]
    previous = ['m1','m3','m1+m3']
    labels,groups = scoring.extend(names,previous,{'public':[0,1]})
    assert len(labels)==132870 and not any('inheritance_joint' in k for k in labels)
    assert np.asarray(labels)[groups['history1028']].tolist()==previous+['paths_joint']
    assert len(groups['refits'])==3 and labels[groups['refits'][-1]]=='inheritance_displaced+inheritance_mean'
