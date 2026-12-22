"""Synthetic and independent optimization checks for study 617."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.systems_translation_diagnostic import (
    VERSIONS, affine, origin, crossfit, bootstrap, aggregate, expand, stratified, clock_key,
    duplicate_labels, nested, FIXED)
from vhcell.systems_translation import Clocks, alternatives, conditional


def independent_lp(x,y,intercept):
    # One variable for each absolute deviation and the two calibration parameters.
    n=len(x)
    side=np.column_stack([x,np.ones(n)])
    A=np.block([[side,-np.eye(n)],[-side,-np.eye(n)]])
    fit=linprog(np.r_[0.,0.,np.ones(n)/n],A_ub=A,b_ub=np.r_[y,-y],
                bounds=[(0,None),(None,None) if intercept else (0,0)]+[(0,None)]*n,
                method='highs-ds')
    assert fit.success
    return fit.fun


@pytest.mark.parametrize('trial',range(8))
def test_lad_independent_linear_program(trial):
    rng=np.random.default_rng(trial)
    x=rng.normal(size=31+trial)
    y=.32*x+.015+rng.normal(size=len(x))*.09
    if trial==1:
        x[:]=0.
    if trial==2:
        x[:]=4.
    if trial==3:
        y=-3*x
    if trial==4:
        x=np.round(x)
        y=np.round(y,1)
    if trial==5:
        y=.73*x+.12
    if trial==6:
        y[:]=1.
    if trial==7:
        x[::2]=0.
        y[-1]+=30
    for func,free in ((affine,True),(origin,False)):
        slope,offset,gap=func(x,y)
        assert np.isfinite([slope,offset,gap]).all() and slope>=0 and 0<=gap<1e-9
        if not free:
            assert offset==0.
        assert abs(np.abs(slope*x+offset-y).mean()-independent_lp(x,y,free))<1e-8


def test_chromosome_leakage_and_nested_deletion():
    rng=np.random.default_rng(77)
    x=rng.normal(size=(5,60))
    x[0]=0
    y=.61*x[1]-.02+rng.normal(size=60)*.4
    c=np.arange(60)%4
    p,b,gap=crossfit(x,y,c)
    assert p.shape==(6,5,60) and b.shape==(4,6,5,2) and gap<1e-9
    for block in np.unique(c):
        test=c==block
        damaged=y+test*10000
        other,weights,_=crossfit(x,damaged,c)
        np.testing.assert_array_equal(other[:,:,test],p[:,:,test])
        np.testing.assert_array_equal(b[block],weights[block])
        np.testing.assert_allclose(p[VERSIONS.index('affine'),0,test],np.median(y[~test]))
    scores,worst=nested(x,y,c)
    assert worst<1e-9
    for i in np.unique(c):
        take=c!=i
        direct,_,_=crossfit(x[:,take],y[take],np.unique(c[take],return_inverse=True)[1])
        np.testing.assert_allclose(scores[i],np.abs(direct[-1]-y[take]).mean(1),atol=1e-11)


def test_sampling_unbalanced_blocks():
    v=np.arange(33,dtype=float).reshape(3,11)
    idx=np.repeat(np.arange(4),[2,3,2,4])
    t,n=aggregate(v,idx)
    w=bootstrap(4,17)
    assert w.shape==(22,4)
    for i,sample in enumerate([range(4),*[np.delete(np.arange(4),k) for k in range(4)],
                               *np.random.default_rng(617).integers(4,size=(17,4))]):
        rows=np.concatenate([np.flatnonzero(idx==j) for j in sample])
        np.testing.assert_allclose(w[i]@t/(w[i]@n),v[:,rows].mean(1))


def test_demand_support_permutation_and_factorial():
    n=24
    z=np.sin(np.arange(n)*.7)
    z[-1]=np.nan
    w=np.arange(n,dtype=float)
    c=Clocks(np.arange(n)+6.,np.arange(n)+150.,np.arange(n)*20+350.,w)
    masks=dict(finite_rna=np.isfinite(z),modeled=np.arange(n)<15,rna_measured=np.zeros(n,bool),
               protein_measured=np.ones(n,bool),span_known=np.ones(n,bool))
    draw=stratified(c,masks,np.random.default_rng(617))
    assert draw[0]==0 and draw[-1]==w[-1] and np.array_equal(np.sort(draw[:15]),w[:15])
    assert not np.array_equal(draw,w)
    raw=alternatives(z,c,masks)
    bank=expand(z,c,masks,raw,repeats=3)
    assert np.array_equal(bank[FIXED],raw['translation_fixed_pool'])
    uniform=replace(c,protein=np.full(n,1440.))
    expected=conditional(np.nan_to_num(z),uniform)['fixed_pool']
    expected[-1]=0.
    np.testing.assert_allclose(bank[clock_key('uniform_protein','fixed_pool')],expected)
    assert all(v[-1]==0 for v in bank.values())
    with pytest.raises(ValueError):
        expand(z,c,masks,raw|{FIXED:raw[FIXED]+1.},repeats=1)


def test_duplicates_across_scaled_methods():
    labels=['a','b','c','d']
    p=np.array([[0.,2.],[1e-15,2.],[0.,3.],[0.,3.+1e-7]])
    assert duplicate_labels(labels,p)=={'b':'a'}


def test_effect_pair_and_interaction_direct_draws():
    from scripts.systems_translation_diagnostic import paired_effects
    c=np.array(['1','2','2','2','X'])
    cost=np.array([[1.,2.,.3,.5,.1],[.5,2.,.7,.3,.2],[0.,.1,.3,1.,1.],[2.,4.,.2,0.,.3]])
    labels=['raw/fixed','raw/none','raw/uniform_fixed','raw/uniform_none']
    contrasts=[(labels[0],labels[1],None,None),(labels[0],labels[1],labels[2],labels[3])]
    rows,leave=paired_effects('example',cost,c,labels,contrasts,100)
    idx=np.unique(c,return_inverse=True)[1]
    skips=np.vstack([np.delete(np.arange(3),k) for k in range(3)])
    samples=np.random.default_rng(617).integers(3,size=(100,3))
    def score(draw):
        sample=np.concatenate([np.flatnonzero(idx==j) for j in draw])
        return cost[:,sample].mean(1)
    for k,row in enumerate(rows):
        def difference(v):
            return v[1]-v[0]-k*(v[3]-v[2])
        assert row['gain']==pytest.approx(difference(cost.mean(1)))
        assert row['lower95']==pytest.approx(np.quantile([difference(score(s)) for s in samples],.025))
        lp=[r['gain'] for r in leave if r['interaction']==row['interaction']]
        np.testing.assert_allclose(lp,[difference(score(s)) for s in skips])
    assert rows[-1]['pct'] is None


def test_predeclared_contrasts_and_empty_groups():
    from scripts.systems_translation_diagnostic import comparisons, subgroups
    names=[]
    for mode in ('translation','no_pool','fixed_pool','partial_permuted','fixed_permuted'):
        for clock in ('recorded','uniform_rna','uniform_protein','uniform','shuffle_known'):
            names.append(clock_key(clock,mode))
    names+=['zero','rna_1000']
    entries=comparisons(names)
    assert len(entries)==len(set(entries))
    assert ('affine/'+FIXED,'affine/translation_no_pool',None,None) in entries
    masks={key:np.zeros(5,bool) for key in ('rna_measured','protein_measured','finite_rna','span_known','demand')}
    groups=list(subgroups(masks))
    assert len(groups)==14 and sum(int(mask.sum()) for _,mask in groups)==30
