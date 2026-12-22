import numpy as np
from scripts import trajectory1053_score as score


def test_roster_counts_exclude_candidate_mixtures_but_keep_controls():
    before = ['zero','1022.coupled','1050.erk']
    labels,parts,groups = score.roster(before)
    assert all(0 not in v for v in groups.values())
    assert len(groups['local'])==13+3*78 and len(groups['union'])==247+3
    assert len(labels)==251 and len(parts)==248
    assert all(i and j for i,j,w in parts[1:])
    assert labels[groups['parent'][0]]=='1022.coupled'
    assert labels[groups['early'][0]]=='1050.erk'


def test_time_alignment_is_exact_and_preserves_gene_order():
    q = np.arange(2*4*3).reshape(2,4,3)
    y = score.entries(q,[20,60,90],[90,60],[1,0,1],[1,0,0])
    np.testing.assert_array_equal(y,q[:,[1,0,1],[1,2,2]])
    with np.testing.assert_raises(AssertionError):
        score.entries(q,[20,60,90],[40,60],[1,0,1],[1,0,0])


def test_advance_requires_both_programs_and_every_omission():
    row = dict(gain=.02,lower_97_5=.01,omissions=[.01,.04])
    contests = ['union','1053.zero_mean','1053.parent','1053.empirical']
    histories = {name:{key:row.copy() for key in contests} for name in score.early.PRIMARY}
    assert score.passed(histories)==(True,True)
    histories['GSE69822_coding']['1053.zero_mean']['lower_97_5']=-.001
    assert score.passed(histories)==(True,False)
    histories['Weizmann_modeled']['union']['omissions']=[.001,0.]
    assert score.passed(histories)==(False,False)
