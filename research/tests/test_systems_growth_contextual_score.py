"""933. Eligibility of every comparison and primary pass criterion."""
import numpy as np
from scripts import systems_growth_contextual_score as scorer


def test_roster():
    labels=[str(i) for i in range(300)]+scorer.src.NAMES
    names,ix=scorer.old.mix(labels)
    groups=scorer.groups(ix)
    assert len(names)==47587 and names[-1]=='contextual933'
    assert list(map(len,groups.values()))==[47586,44851,45150,308,36,42196]
    for key,count in [('previous',300),('pre_factors',291)]:
        expected=scorer.old.mix(labels[:count])[0]
        assert set(np.asarray(names)[groups[key]])==set(expected)
    assert set(ix[groups['controls']].ravel())==set(range(300,308))
    assert all(ix[g].max()<308 for g in groups.values())


def test_qualification_requires_positive_both_sites():
    panels={site+'_date':dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in ['all','anchor','uniform933','unthinned933','no_curve933','displaced933']})
              for site in ('FF','FG')}
    assert all(scorer.decide(panels).values())
    panels['FF_date']['groups']['displaced933']['worst_deletion']=0.
    panels['FG_date']['groups']['all']['ci']['0.975'][0]=-.01
    decision=scorer.decide(panels)
    assert not decision['all'] and not decision['attribution']
    assert decision['anchor'] and decision['uniform933']
