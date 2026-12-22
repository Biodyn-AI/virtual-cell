"""Integration checks with exact reaction masks and synthetic profiles."""
import numpy as np
import pytest
from scripts.systems_capacity import bind, folds, recheck, comparisons, consistency
from test_systems_capacity import A,B,C,regulation,routes


def test_independent_infix_catches_algebraic_change_and_missing():
    model,metadata,incidence=regulation()
    mapping,groups=bind(model,metadata,incidence)
    log=np.array([[0.,0.,0.],[-1.,1.,8.]])
    mask=np.ones(3,bool)
    f=folds(model.rules,mapping,log,mask,'mean')
    text=[A,B,f'({A} and {B}) or {A}',f'({A} and {B}) or {A}',C,f'({A} and {B}) or {C}','']
    assert recheck(f,log,mask,'mean',mapping,text,groups['all'])<1e-14
    with pytest.raises(ArithmeticError):
        recheck(f,log,mask,'max',mapping,text,groups['all'])
    f[0,-1]=1.
    with pytest.raises(ArithmeticError):
        recheck(f,log,mask,'mean',mapping,text,groups['all'])


def test_comparison_axes_and_ordered_peer_contrast():
    groups=dict(all=np.ones(3,bool),unique=np.ones(3,bool),direct=np.array([1,0,0],bool),
                mixed=np.array([0,1,0],bool),added=np.array([0,0,1],bool))
    profiles={('full',rule,key):np.array([[1.,1.,1.],[1.,k,2.]])
              for rule in ('mean','max') for key,k in [('all',4.),('original',1.)]}
    profiles['full','mean','peer']=np.array([[1.,1.,1.],[1.,2.,2.]])
    rows=list(comparisons(profiles,groups,[0,10]))
    ids={(r['mode'],r['rule'],r['mask'],r['contrast'],r['scope'],r['minutes']) for r in rows}
    assert len(rows)==len(ids)
    assert all(r['max_abs']==0 for r in rows if r['contrast']=='max_minus_mean')
    for expected,label in [(2.,'all_minus_original'),(1.,'peer_minus_original'),(1.,'all_minus_peer')]:
        hit,=[r for r in rows if r['scope']=='mixed' and r['contrast']==label and r['minutes']=='peak' and r['rule']=='mean']
        assert hit['max_abs']==expected


def test_fixed_objective_replay_with_a_negative_and_a_positive_cost_change():
    model=routes()
    panels={('full',rule,key):np.array([[np.nan,1.,1.,np.nan],[np.nan,.5,2.,np.nan]])
            for rule in ('mean','max') for key in ('all','original')}
    rows,v,y=consistency(model,panels,np.array([False,True,True,False]),[0,10])
    assert len(rows)==1+4*2+2
    assert v.shape==(11,4) and y.shape==(11,2)
    assert max(abs(r['change_pct']) for r in rows)<1e-10
    assert {r['form'] for r in rows}=={'split','epigraph'}
