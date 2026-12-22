import numpy as np
from scripts import systems_division_growthclock_score as scoring


def test_keep_prior_entries_and_exclude_new_nominee_pairs():
    names = [f'm{i}' for i in range(515)]+['inheritance_joint',*scoring.m.NAMES[:-1]]
    previous = ['m1','m3','m1+m3']
    labels,groups = scoring.extend(names,previous,{'public':[0,1]})
    assert len(labels)==138601 and not any('growthclock_joint' in k for k in labels)
    assert np.asarray(labels)[groups['history1030']].tolist()==previous+['inheritance_joint']
    assert len(groups['refits'])==3 and labels[groups['refits'][-1]]=='growthclock_short+growthclock_flat'


def test_decomposition_keeps_original_recording_weights():
    fields=np.array([4,4,4,7])
    called=np.array([1,0,1,1])
    born=np.array([False,False,True,True])
    anchor=np.full(4,.4)
    own=np.array([.5,.25,.3,.2])
    gain=scoring.parts(fields,called,born,anchor,own)
    delta=(anchor-called)**2-(own-called)**2
    np.testing.assert_allclose(gain,[[delta[1]/3,delta[0]/3,0.,delta[2]/3],[0,0,0,delta[3]]])

