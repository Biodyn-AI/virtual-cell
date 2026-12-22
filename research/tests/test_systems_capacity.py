"""Small capacity and stoichiometric problems with explicit analytical answers."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from scipy import sparse
import pytest

from scripts.systems_capacity import (bind, folds, protein, changes, costs, lower_bound,
                                      boundary, solve, assessment, sha)
from vhcell.systems_metabolic import MetabolicModel, parse_rule

A, B, C = ('ENSG'+str(i).zfill(11) for i in [1,2,3])


def regulation():
    nested = parse_rule(f'({A} and {B}) or {A}')
    rules = (A, B, nested, nested, C, parse_rule(f'({A} and {B}) or {C}'), None)
    model = SimpleNamespace(gene_symbols={A:'GA', B:'GB', C:'GC'},rules=rules)
    meta = dict(genes=np.array(['GB','GA','GC']),ensembl=np.array([B,A,'']),
                modeled=np.array([False,True,False]),gpr_complete=np.array([1,1,1,1,0,0,0],bool))
    incidence = sparse.csr_matrix([[0,1,1,1,0,1,0],[1,0,1,1,0,1,0],[0]*7])
    return model,meta,incidence


def test_nested_repetitions_do_not_flatten_or_count_unknown_genes():
    model,meta,incidence=regulation()
    mapping,groups=bind(model,meta,incidence)
    assert mapping=={A:1,B:0}
    assert [np.flatnonzero(groups[k]).tolist() for k in ('all','unique','direct','mixed','added')]==[
        [0,1,2,3],[0,1,2],[0],[2,3],[1]]
    log=np.array([[0.,0.,0.],[-1.,1.,8.]])
    for mask,mean in [(np.ones(3,bool),1.25),(meta['modeled'],1.5)]:
        expected=np.array([2.,.5 if mask[0] else 1.,mean,mean,np.nan,np.nan,np.nan])
        capacity=folds(model.rules,mapping,log,mask,'mean')
        np.testing.assert_array_equal(capacity[1],expected)
        np.testing.assert_array_equal(capacity[0,:4],np.ones(4))
        np.testing.assert_array_equal(folds(model.rules,mapping,log,mask,'max')[1,2:4],[2.,2.])
    with pytest.raises(ValueError):
        folds(model.rules,mapping,log,meta['modeled'],'unknown')


@pytest.mark.parametrize('bad',['symbol','complete','incidence','duplicate','other_id'])
def test_bad_identity_and_incomplete_masks_fail_closed(bad):
    model,meta,incidence=regulation()
    if bad=='symbol':
        model.gene_symbols[B]='GA'
    if bad=='complete':
        meta['gpr_complete'][5]=True
    if bad=='incidence':
        incidence[0,1]=0
    if bad=='duplicate':
        meta['genes'][0]='GA'
    if bad=='other_id':
        meta['ensembl'][0]=C
    with pytest.raises(ValueError):
        bind(model,meta,incidence)


def test_alignment_and_unchanged_start(tmp_path):
    p=tmp_path/'example.npz'
    base=dict(genes=['a','b'],minutes=[0,5],protein=[[0.,0.],[1.,2.]])
    np.savez(p,**base)
    np.testing.assert_array_equal(protein(p,sha(p),base['genes'],base['minutes']),base['protein'])
    with pytest.raises(ValueError):
        protein(p,'a'*64,base['genes'],base['minutes'])
    for alter in [dict(genes=['b','a']),dict(minutes=[0,4]),dict(protein=[[1.,0.],[1.,2.]]),
                  dict(protein=[[0.,0.],[np.nan,2.]]),dict(protein=[[0.,0.]])]:
        np.savez(p,**(base|alter))
        with pytest.raises(ValueError):
            protein(p,sha(p),base['genes'],base['minutes'])


def test_threshold_and_peak_scopes_are_literal():
    diff=np.array([[.001,-.002,0.,np.nan],[-.008,.007,.012,np.nan]])
    rows=list(changes(diff,np.array([1,1,1,0],bool),[0,5]))
    assert [r['above_001'] for r in rows]==[1,3,3]
    assert [r['above_01'] for r in rows]==[0,1,1]
    assert [r['positive'] for r in rows]==[0,2,2]
    assert rows[-1]['negative']==1 and rows[-1]['max_abs']==.012
    assert rows[-1]['mean_abs']==pytest.approx(.009)
    assert rows[-1]['minutes']=='peak'


def routes():
    # Fixed import −3, two alternative sinks, and a disconnected reversible cycle.
    return MetabolicModel(S=sparse.csc_matrix([[1.,1.,1.,0.],[0.,0.,0.,1.]]),
        reaction_ids=('uptake','A','B','loop'),metabolite_ids=('pool','other'),
        lower=np.array([-3.,0.,0.,-5.]),upper=np.array([-3.,4.,4.,5.]),
        gene_symbols={},rules=(None,)*4)


def test_reductions_only_and_bound_costs():
    q=costs(np.array([np.nan,.5,.75,2.]),np.array([False,True,True,True]))
    np.testing.assert_allclose(q,[1.,2.,4/3,1.])
    with pytest.raises(ValueError):
        costs(np.array([np.nan,0.]),np.array([False,True]))
    with pytest.raises(ValueError):
        costs(np.array([1.,np.nan]),np.array([False,True]))
    info=boundary(routes(),q,np.array([-3.,0.,3.,0.]))
    assert info['forced_cost']==info['floor']==info['fixed_cost']==3.
    assert info['one_sided_cost']==7.


def test_signed_dual_and_rerouting():
    model=routes()
    q=np.array([1.,2.,4/3,1.])
    # At y=(4/3,0) the minimum of q|v|−(S.T@y)v over bounds is seven.
    assert lower_bound(model,q,np.array([4/3,0]))==pytest.approx(7.)
    assert lower_bound(model,q,np.array([-3.,2.]))<7.
    for form in ('split','epigraph'):
        v,y=solve(model,q,form)
        np.testing.assert_allclose(v,[-3.,0.,3.,0.],atol=1e-8)
        row=assessment(model,q,v,y,np.array([-3.,3.,0.,0.]),6.)
        assert row['cost']==pytest.approx(7.)
        assert row['fixed_witness']==9.
        assert row['dual_gap']<1e-8
        with pytest.raises(ArithmeticError):
            assessment(model,q,v,np.zeros(2),v,6.)
        with pytest.raises(ArithmeticError):
            assessment(model,q,v+1.,y,v,6.)


def test_reversible_negative_branch_and_no_hypothetical_floor():
    model=replace(routes(),lower=np.array([3.,-4.,-4.,-5.]),upper=np.array([3.,4.,4.,5.]))
    q=np.array([1.,1.,2.,1.])
    v,y=solve(model,q,'split')
    np.testing.assert_allclose(v,[3.,-3.,0.,0.],atol=1e-8)
    assert lower_bound(model,q,y)==pytest.approx(6.)
    with pytest.raises(ArithmeticError):
        assessment(model,q,v,y,v,0.)


def test_small_dual_contraction_does_not_change_primal_or_accept_wrong_answer():
    model=replace(routes(),upper=np.array([-3.,1e5,1e5,5.]))
    q=np.ones(4)
    v=np.array([-3.,3.,0.,0.])
    y=np.array([1.+5e-10,0.])
    assert lower_bound(model,q,y)<6.-1e-6
    row=assessment(model,q,v,y,v,6.)
    assert row['raw_dual']<6.-1e-6 and row['dual_scale']==1.-1e-9
    assert row['cost']==6. and row['dual_gap']<1e-8
    with pytest.raises(ArithmeticError):
        assessment(model,q,v,y+.1,v,6.)
