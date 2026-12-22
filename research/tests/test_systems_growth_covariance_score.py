"""956. Exact inherited comparisons and independent single-line decision."""
import numpy as np
from itertools import combinations
from scripts import systems_growth_covariance_score as scorer


def labels():
    grid = scorer.src.grid.GRID
    other = list(grid)+[q+x+'+'+y for x,y in combinations(grid[1:],2) for q in ('','25:','75:')]
    bank = other+[str(i) for i in range(328-len(other))]
    n = scorer.src.grid.NAMES
    return [str(i) for i in range(327)]+n[:-1]+['old231.'+k for k in bank]+n[-1:]+scorer.src.NAMES


def test_preserve_field():
    roster = labels()
    names,ix,groups = scorer.field(roster)
    before,idx = scorer.src.prior.mix(roster[:664])
    assert len(set(names))==len(names)==61048 and names[-1]=='covariance956'
    assert names[:57952]==before and len(groups['previous'])==57952
    np.testing.assert_array_equal(idx,ix[:57952])
    for name,ids in scorer.src.prior.groups(idx,roster[:664]).items():
        np.testing.assert_array_equal(groups['951_'+name],ids)
    assert [len(groups[k]) for k in ['singles','controls','matched','new_matched']]==[348,36,66,15]
    assert all(ix[field].max()<=671 for field in groups.values())


def test_independent_gate():
    keys=['all','matched','anchor','middle956','conditional956','independent956','reversed956']
    panels={s+'_'+v:dict(groups={k:dict(ci={'0.975':[.01,.3]},worst_deletion=.01)
              for k in keys}) for s in ('FF','FG') for v in ('date','single','multiple')}
    panels['FF_single']['groups']['all']['worst_deletion']=0.
    panels['FG_multiple']['groups']['conditional956']['ci']['0.975'][0]=-.01
    decision=scorer.decide(panels)
    assert not decision['single']['all'] and decision['date']['all'] and decision['multiple']['all']
    assert not decision['multiple']['attribution'] and decision['date']['attribution']
