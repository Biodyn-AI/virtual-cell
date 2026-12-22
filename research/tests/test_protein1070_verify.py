import numpy as np
import pytest
from scripts import protein1070_verify as check


def test_replay_uses_tie_midpoints_and_all_quarter_mixtures():
    y = np.repeat(np.array([[0,0,9,5]]).T,6,axis=1)
    p = np.zeros((10,4,6))
    p[0] = np.array([.25,.25,.875,.625])[:,None]
    p[1] = 1.
    labels = check.raw.names(check.METHODS,True)
    loss = check.raw.losses(p,y)
    assert len(labels)==len(loss)==118 and loss[0]==0.
    k = labels.index('25:graph1070/visible+graph1070/basic')
    assert loss[k]==np.mean((p[0]-.25)**2)
    assert all('graph1070+' not in label for label in labels)


def test_separate_decision_checks_both_draw_sizes_and_omissions():
    def record():
        return dict(gain=.02,omissions=[.01,.01],
                    absolute={n:{'97.5':[.01,.03]} for n in ('16384','65536')})
    keys = ['previous','full',*check.METHODS[1:]]
    sites = {s:{key:record() for key in keys} for s in check.prior.SITES}
    for s in list(sites)[1::2]:
        sites[s]['graph1070/anchor']['omissions'][0] = -.03
    decision = check.decision(sites)
    assert decision['qualifies'] and not decision['attribution']['qualifies']
    sites['CAVA']['full']['absolute']['16384']['97.5'] = [-.02,-.01]
    assert check.decision(sites)['adverse']==['CAVA']
    assert not check.decision(sites)['qualifies']


def test_registry_requires_1059_fixed_reference_and_complete_graph_bank():
    rows = {k:{} for k in ['full','public','historical','controls','previous',
                            'orderflow991','coalitions1031','context1059',
                            *check.METHODS[1:],*['previous/'+v for v in check.METHODS]]}
    check.registry(rows)
    rows['rehearse1048'] = rows.pop('context1059')
    with pytest.raises(AssertionError):
        check.registry(rows)
