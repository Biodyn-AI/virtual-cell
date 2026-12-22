"""Synthetic historical field, aligned anchors and advancement gates."""
import numpy as np
from scripts import systems_growth_context_score as score


def test_membership():
    labels = [str(i) for i in range(255)]+score.src.NAMES
    names,ix = score.old.mix(labels)
    groups = score.fields(ix)
    assert len(names)==34717 and len(set(names))==len(names)
    assert list(map(len,groups.values()))==[34716,263,32386,32640,15]
    assert set(np.array(names)[groups['previous']])==set(score.old.mix(labels[:255])[0])
    assert np.unique(ix[groups['matched']]).tolist()==[255,257,259,261,262]
    assert max(np.max(ix[g]) for g in groups.values())==262


def test_rules():
    panels = {site+'_date':dict(groups={k:dict(ci={'0.975':[.1,.3]},worst_deletion=.1)
              for k in ('all','anchor','levels885')}) for site in ('FF','FG')}
    assert all(score.decide(panels).values())
    panels['FG_date']['groups']['all']['worst_deletion'] = 0
    panels['FF_date']['groups']['anchor']['ci']['0.975'][0] = -.1
    assert score.decide(panels)==dict(all=False,anchor=False,levels885=True)
