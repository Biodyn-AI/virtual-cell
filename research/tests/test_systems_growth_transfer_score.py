"""940. Comparison roster and both primary pass conditions."""
import numpy as np
from scripts import systems_growth_transfer_score as scorer


def test_roster():
    labels=[str(i) for i in range(309)]+scorer.src.NAMES
    names,ix=scorer.old.mix(labels)
    groups=scorer.groups(ix)
    assert len(names)==50404 and names[-1]=='transfer940'
    assert list(map(len,groups.values()))==[50403,47587,47895,317,36,44851]
    for key,count in [('previous',309),('pre_attention',300)]:
        expected=scorer.old.mix(labels[:count])[0]
        assert set(np.asarray(names)[groups[key]])==set(expected)
    assert set(ix[groups['controls']].ravel())==set(range(309,317))
    assert all(ix[g].max()<317 for g in groups.values())


def test_qualification_requires_positive_both_sites():
    panels={site+'_date':dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in ['all','anchor','static940','independent940','intercept940','shifted940']})
              for site in ('FF','FG')}
    assert all(scorer.decide(panels).values())
    panels['FF_date']['groups']['shifted940']['worst_deletion']=0.
    panels['FG_date']['groups']['all']['ci']['0.975'][0]=-.01
    decision=scorer.decide(panels)
    assert not decision['all'] and not decision['attribution']
    assert decision['anchor'] and decision['independent940']
