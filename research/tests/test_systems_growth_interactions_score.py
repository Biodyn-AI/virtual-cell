"""946. Comparison roster and both primary pass conditions."""
import numpy as np
from scripts import systems_growth_interactions_score as scorer


def test_roster():
    labels=[str(i) for i in range(318)]+scorer.src.NAMES
    names,ix=scorer.old.mix(labels)
    groups=scorer.groups(ix)
    assert len(names)==53302 and names[-1]=='interactions946'
    assert list(map(len,groups.values()))==[53301,50404,50721,326,36,47587]
    for key,count in [('previous',318),('pre_calendar',309)]:
        expected=scorer.old.mix(labels[:count])[0]
        assert set(np.asarray(names)[groups[key]])==set(expected)
    assert set(ix[groups['controls']].ravel())==set(range(318,326))
    assert all(ix[g].max()<326 for g in groups.values())


def test_qualification_requires_positive_both_sites():
    panels={site+'_date':dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in ['all','anchor','unit946','tangent946','unshrunk946','swapped946']})
              for site in ('FF','FG')}
    assert all(scorer.decide(panels).values())
    panels['FF_date']['groups']['swapped946']['worst_deletion']=0.
    panels['FG_date']['groups']['all']['ci']['0.975'][0]=-.01
    decision=scorer.decide(panels)
    assert not decision['all'] and not decision['attribution']
    assert decision['anchor'] and decision['tangent946']
