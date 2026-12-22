"""Small checks for 891 label eligibility and explicit decision criteria."""
import numpy as np
from scripts import systems_growth_surface_score as s


def test_registration():
    labels = [str(i) for i in range(264)]+s.src.NAMES
    names,ix = s.old.mix(labels)
    groups = s.groups(ix)
    assert len(names)==37129 and names[-1]=='surface891'
    assert list(map(len,groups.values()))==[37128,34717,34980,272,36,32386]
    for key,m in [('previous',264),('pre_controls',255)]:
        expected = s.old.mix(labels[:m])[0]
        assert set(np.asarray(names)[groups[key]])==set(expected)
    assert set(ix[groups['controls']].ravel())==set(range(264,272))
    assert all(ix[g].max()<272 for g in groups.values())


def test_advancement():
    panels = {site+'_date':dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in ['all','empty891','pair891','permuted891']}) for site in ('FF','FG')}
    assert all(s.decide(panels).values())
    panels['FF_date']['groups']['pair891']['worst_deletion'] = 0.
    panels['FG_date']['groups']['all']['ci']['0.975'][0] = -.01
    decision = s.decide(panels)
    assert not decision['all'] and not decision['attribution']
    assert decision['empty891'] and decision['permuted891']
