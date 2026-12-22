"""951. Exact union, comparison strata and attribution gates."""
import numpy as np
from itertools import combinations
from scripts import systems_growth_geometry_score as scorer


def labels():
    new = scorer.src.NAMES
    grid = scorer.src.GRID
    other = list(grid)+[q+x+'+'+y for x,y in combinations(grid[1:],2) for q in ('','25:','75:')]
    bank = other+[str(i) for i in range(328-len(other))]
    return [str(i) for i in range(327)]+new[:-1]+['old231.'+k for k in bank]+new[-1:]


def test_fields():
    original = labels()
    names,ix = scorer.mix(original)
    fields = scorer.groups(ix,original)
    assert len(names)==len(set(names))==57952 and names[-1]=='geometry951'
    assert list(map(len,fields.values()))==[57951,53302,53628,339,36,50404,56280,497,16,15]
    for key,n in [('previous',327),('pre_shift',318)]:
        assert set(scorer.old.mix(original[:n])[0])==set(np.asarray(names)[fields[key]])
    assert set(ix[fields['matched']].ravel())=={327,330,331,332,333}
    assert max(np.max(ix[g]) for g in fields.values())==662


def test_gate_requires_correct_affiliation():
    panels={site+'_date':dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in ['all','matched','anchor','center951','summary951','uncoupled951','reversed951']})
              for site in ('FF','FG')}
    assert all(scorer.decide(panels).values())
    panels['FG_date']['groups']['matched']['worst_deletion']=0.
    panels['FF_date']['groups']['all']['ci']['0.975'][0]=-.01
    decision=scorer.decide(panels)
    assert not decision['all'] and not decision['attribution']
    assert decision['anchor'] and decision['center951']
