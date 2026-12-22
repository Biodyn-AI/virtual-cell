"""Eligibility, reselection of historical winners and pass rules for 906."""
import numpy as np
from scripts import systems_growth_heterogeneity_score as score


def test_registration():
    labels = [str(i) for i in range(282)]+score.src.NAMES
    names,ix = score.old.mix(labels)
    groups = score.groups(ix)
    assert len(names)==42196 and names[-1]=='heterogeneity906'
    assert list(map(len,groups.values()))==[42195,39622,39903,290,36,37129]
    for key,m in [('previous',282),('pre_susceptibility',273)]:
        expected = score.old.mix(labels[:m])[0]
        assert set(np.asarray(names)[groups[key]])==set(expected)
    assert set(ix[groups['controls']].ravel())==set(range(282,290))
    assert all(ix[g].max()<290 for g in groups.values())


def test_rules():
    panels = {site+'_date':dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in ['all','susceptibility897','raw906','rotated906','median906','uniform906']})
              for site in ('FF','FG')}
    assert all(score.decide(panels).values())
    panels['FF_date']['groups']['rotated906']['worst_deletion'] = 0.
    panels['FG_date']['groups']['all']['ci']['0.975'][0] = -.01
    decision = score.decide(panels)
    assert not decision['all'] and not decision['attribution']
    assert decision['raw906'] and decision['median906']
