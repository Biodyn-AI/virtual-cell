"""881 synthetic release and competition guards."""
import numpy as np
import pandas as pd
import pytest
from scripts import systems_growth_transport_test as score


def example():
    rng = np.random.default_rng(99)
    rows = pd.DataFrame(dict(pair=list('AAAABBBCCDDE'),line=list('abcdabbcccaa'),
                             date=list('aaabbcddddee'),experiment=range(12)))
    names = ['nci']+[f'h{i}' for i in range(239)]+score.net.NAMES+score.METHODS
    p = rng.normal(3,1,size=(len(rows),len(names)))
    single = rows.groupby('pair').line.transform('nunique')==1
    p[:,247] = np.where(single,p[:,245],p[:,246])
    p[:,249] = np.where(single,p[:,246],p[:,245])
    for i,j in [(251,248),(252,249),(253,250),(254,247)]:
        p[:,i] = .65*p[:,j]+.2*p[:,242]+.15*p[:,240]
    return rows,names,p,rng.normal(2,1,len(rows))


def test_exact_field():
    rows,names,p,_ = example()
    methods,edges = score.old.mix(names)
    field = score.fields(edges)
    assert [len(g) for g in field.values()]==[32385,254,28920,29891,30135]
    prior,_ = score.old.mix(names[:245])
    assert set(np.asarray(methods)[field['previous']])==set(prior)
    assert methods[-1]=='transport' and all(edges[g].max()<254 for g in field.values())
    score.validate(rows,names,p)
    p[:,1] = 2*p[:,-1]-p[:,0]
    with pytest.raises(ValueError):
        score.validate(rows,names,p)


def test_weighted_split():
    rows,names,p,y = example()
    part = score.contributions(rows,p[:,10],p[:,-1],y)
    expected = pd.Series(abs(p[:,10]-y)-abs(p[:,-1]-y)).groupby(rows.pair).mean().mean()
    assert sum(z['pairs'] for z in part.values())==5
    np.testing.assert_allclose(sum(z['contribution'] for z in part.values()),expected)


def test_decisions():
    def group():
        return dict(ci={'0.975':[.01,1.]},worst_deletion=.01)
    panels = {site+'_date':dict(groups={k:group() for k in ['all','uniform_blend880',
               'reverse_blend880','median_blend880']}) for site in ('FF','FG')}
    assert all(score.decisions(panels).values())
    panels['FF_date']['groups']['reverse_blend880']['worst_deletion'] = 0.
    panels['FG_date']['groups']['all']['ci']['0.975'][0] = -.01
    assert score.decisions(panels)==dict(all=False,tilt=False,auxiliary=True)
