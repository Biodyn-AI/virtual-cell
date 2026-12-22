"""Static arithmetic/structure controls, without importing model functions."""
import ast
import hashlib

import pytest
from vhcell.isosplicer_readiness import arithmetic,default_parameters,template_budget


def test_restricted_arithmetic_preserves_source_three_significant_digit_rounding():
    number=lambda text:arithmetic(ast.parse(text,mode='eval').body,{'u1':3053342.17,'sf':3})
    assert number('float(f"{u1:.{sf}g}")')==3050000.
    assert number('int(4/3*3.1415926535*(6e-6)**3*1000/1e-15)')==904


@pytest.mark.parametrize('text',['__import__("os")','np.exp(1)','x[0]','True','open("file")'])
def test_static_arithmetic_never_executes_calls_attributes_or_array_access(text):
    with pytest.raises(ValueError):arithmetic(ast.parse(text,mode='eval').body,{})


def test_source_default_extraction_stops_before_any_dataframe_or_model_call():
    source=b'''def setSimVars(varsFile=None,nucR=6e-6,cellR=9e-6):
    if varsFile is None:
        sf=3
        cellV=4/3*3.1415926535*cellR**3*1000/1e-15
        nucV=int(4/3*3.1415926535*nucR**3*1000/1e-15)
        u1=1661e-9*6.02e23*cellV*1e-15
        u1c=float(f"{u1:.{sf}g}")
        simVars={'total_u1':[u1c],'V':[nucV],'pb':0,'act':[1/(0.06*60)]}
        simVars=IMPOSSIBLE_SIDE_EFFECT(simVars)
'''
    facts=default_parameters(source,hashlib.sha256(source).hexdigest())
    assert facts['parameters']['total_u1']==3050000.
    assert facts['parameters']['V']==904 and facts['environment']['sf']==3
    with pytest.raises(ValueError):default_parameters(source,'0'*64)


def topology():
    return {'site_labels':['A','a','B','b'],'allowed_splice_pairs':[['A','a'],['B','b']],
        'defined_species':['m_TOY_AaBb'],'gene_length_nt':1000}


def test_template_expansion_is_metadata_only_and_keeps_one_gene_one_transcript():
    facts=template_budget(topology(),elongation=2000,extra_time=60)
    assert facts['expected_species']==29 and facts['expected_reactions']==27
    assert facts['step_nt_per_hook']==33 and facts['completion_hook_count']==31
    assert facts['CLI_horizon_source_time']==90
    assert facts['expected_dummy_jumps']==1800000
    assert facts['model_constructed'] is False


def test_strict_completion_requires_next_hook_even_on_exact_multiple():
    t=topology();t['gene_length_nt']=990
    assert template_budget(t,elongation=2000,extra_time=60)['completion_hook_count']==31


@pytest.mark.parametrize('change',['duplicate_pair','backward_pair','zero_clock','bad_length'])
def test_ambiguous_template_or_nonprogressing_clock_is_rejected(change):
    t=topology();elongation=2000
    if change=='duplicate_pair':t['allowed_splice_pairs'].append(['A','a'])
    if change=='backward_pair':t['allowed_splice_pairs']=[['B','a']]
    if change=='zero_clock':elongation=59
    if change=='bad_length':t['gene_length_nt']=0
    with pytest.raises(ValueError):template_budget(t,elongation=elongation,extra_time=60)
