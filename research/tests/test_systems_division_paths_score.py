import numpy as np
from scripts import systems_division_paths_score as score


def test_keep_all_prior_pairs_but_do_not_mix_new_nominee():
    names = [f'm{i}' for i in range(483)]+list(score.m.parent.NAMES)+list(score.m.NAMES[:-1])
    old = ['m1','m2','m1+m2']
    labels,groups = score.extend(names,old,dict(singles=[0,1],refits=[1],public=[0,2]))
    assert [labels[i] for i in groups['history1021']]==[*old,'axes_joint']
    assert [labels[i] for i in groups['public']]==['m1','m1+m2']
    assert [labels[i] for i in groups['refits']]==['paths_unsigned','paths_short','paths_unsigned+paths_short']
    assert not any('paths_joint' in name for name in labels)
    assert len(labels)==127260


def test_one_failed_omission_is_enough():
    ci = {'absolute':{'975':[.01,.03],'99375':[.001,.04]},'omission':[.005,.01]}
    primary = [{k:ci for k in ('full','assignment',*score.COMPONENT,*score.m.NAMES[:-1])} for _ in range(2)]
    assert score.decisions(primary)['passed']
    primary[1]['full'] = dict(ci,omission=[0,.01])
    assert not score.decisions(primary)['passed']
    primary[1]['paths_rotate'] = dict(ci,absolute={'975':[-.1,.2]})
    assert not score.decisions(primary)['joint']
