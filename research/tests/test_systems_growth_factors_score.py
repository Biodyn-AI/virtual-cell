"""921. Eligibility of every comparison and primary pass criterion."""
import numpy as np
from scripts import systems_growth_factors_score as scorer


def test_roster():
    labels=[str(i) for i in range(291)]+scorer.src.NAMES
    names,ix=scorer.old.mix(labels)
    groups=scorer.groups(ix)
    assert len(names)==44851 and names[-1]=='factors921'
    assert list(map(len,groups.values()))==[44850,42196,42486,299,36,39622]
    for key,count in [('previous',291),('pre_distribution',282)]:
        expected=scorer.old.mix(labels[:count])[0]
        assert set(np.asarray(names)[groups[key]])==set(expected)
    assert set(ix[groups['controls']].ravel())==set(range(291,299))
    assert all(ix[g].max()<299 for g in groups.values())


def test_qualification_requires_positive_both_sites():
    panels={site+'_date':dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in ['all','anchor','intercept921','quadratic921','constant921','displaced921']})
              for site in ('FF','FG')}
    assert all(scorer.decide(panels).values())
    panels['FF_date']['groups']['displaced921']['worst_deletion']=0.
    panels['FG_date']['groups']['all']['ci']['0.975'][0]=-.01
    decision=scorer.decide(panels)
    assert not decision['all'] and not decision['attribution']
    assert decision['anchor'] and decision['intercept921']
