"""Manufactured checks against already-public source algebra, never source code execution."""
import ast
import copy
import hashlib
import math
from pathlib import Path

import pytest

from vhcell import ampk_clamped_receiver as receiver


ROOT=Path(__file__).resolve().parents[1]
PUBLIC_PROOFS={
    'results/ampk_rev1_static_source_audit_v1.json':
        '189c3e573e6de2030281069b9357160f70b04918ee542a76028c244d5ce1a64f',
    'results/ampk_positive_invariance_v1.json':
        'd372f6835762a61091db48d87343fee792365c8164738697bd3cc15a30a12330'}
METABOLIC_FLUXES={'Jgly','Jhydro','JAK','Joxphos','JCK'}


def source_algebra():
    """Read only published symbolic directions/rows, not parameter dictionaries."""
    import json
    proofs=[]
    for name,checksum in PUBLIC_PROOFS.items():
        payload=(ROOT/name).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==checksum
        proofs.append(json.loads(payload))
    rows=proofs[0]['derivative_integer_coefficients']
    directions=[row for row in proofs[1]['directions'] if row[0] not in METABOLIC_FLUXES]
    assert proofs[1]['source_SHA256']==receiver.SOURCE_SHA256
    return rows,directions


def arithmetic(node,values):
    """Independent test-only closed arithmetic; no calls, eval or compilation."""
    if isinstance(node,ast.Constant) and type(node.value) in (int,float):return node.value
    if isinstance(node,ast.Name) and node.id in values:return values[node.id]
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        operand=arithmetic(node.operand,values)
        return operand if isinstance(node.op,ast.UAdd) else -operand
    if isinstance(node,ast.BinOp):
        left,right=arithmetic(node.left,values),arithmetic(node.right,values)
        if isinstance(node.op,ast.Add):return left+right
        if isinstance(node.op,ast.Sub):return left-right
        if isinstance(node.op,ast.Mult):return left*right
        if isinstance(node.op,ast.Div):return left/right
        if isinstance(node.op,ast.Pow) and type(right) is int and right in (2,3,4):return left**right
    raise ValueError('Unsupported manufactured source arithmetic')


def manufactured_inputs():
    state={name:(index+1)/16 for index,name in enumerate(receiver.STATE_NAMES)}
    clamps={'AMP':.125,'ADP':.5,'ATP':2.}
    parameters={name:1.+index/32 for index,name in enumerate(receiver.PARAMETER_NAMES)}
    return state,clamps,parameters


def test_all15_rows_match_public_literal_source_at_manufactured_inputs():
    rows,directions=source_algebra()
    assert receiver.STATE_NAMES==tuple(name for name in rows if name not in {'AMP','ADP','ATP','PCr'})
    assert len(directions)==31 and len({row[0] for row in directions})==24
    dependencies={node.id for row in directions for node in ast.walk(ast.parse(row[4],mode='eval'))
        if isinstance(node,ast.Name)}
    assert dependencies-set(receiver.STATE_NAMES)-set(receiver.CLAMP_NAMES)==set(receiver.PARAMETER_NAMES)
    assert len(receiver.PARAMETER_NAMES)==27 and len(receiver.POSITIVE_PARAMETERS)==8
    for scale in (0.,.25,2.):
        state,clamps,parameters=manufactured_inputs()
        state={name:value*scale for name,value in state.items()}
        values={**state,**clamps,**parameters};fluxes={}
        for name,sign,_,_,expression in directions:
            value=arithmetic(ast.parse(expression,mode='eval').body,values)
            fluxes[name]=fluxes.get(name,0.)+sign*value
        actual=receiver.rhs(state,clamps,parameters)
        assert tuple(actual)==receiver.STATE_NAMES
        for name in receiver.STATE_NAMES:
            assert not (set(rows[name])&METABOLIC_FLUXES)
            expected=math.fsum(coefficient*fluxes[flux] for flux,coefficient in rows[name].items())
            gross=math.fsum(abs(coefficient*fluxes[flux]) for flux,coefficient in rows[name].items())
            assert abs(actual[name]-expected)<=1e-13*max(1.,gross)


def test_five_formal_pool_identities_and_no_energy_feedback():
    rows,_=source_algebra()
    pools=(receiver.AMPK_STATES,('AMPKAR','pAMPKAR'),('Ca','CaCaM'),
        ('CaM','CaCaM'),('CaMKK','CaMKK_act'))
    for pool in pools:
        balance={}
        for name in pool:
            for flux,coefficient in rows[name].items():balance[flux]=balance.get(flux,0)+coefficient
        assert all(value==0 for value in balance.values())
    state,clamps,parameters=manufactured_inputs();before=copy.deepcopy((state,clamps,parameters))
    actual=receiver.rhs(state,clamps,parameters)
    assert (state,clamps,parameters)==before
    assert not (set(actual)&{'AMP','ADP','ATP','PCr'})
    for pool in pools:
        assert abs(math.fsum(actual[name] for name in pool))<=1e-13*max(1.,sum(abs(actual[name]) for name in pool))
    # Clamping changes receiver binding, never creates another energy owner.
    changed={**clamps,'AMP':clamps['AMP']*2}
    assert receiver.rhs(state,changed,parameters)['AMP_AMPK']!=actual['AMP_AMPK']
    # Bound adenylates can enter/leave the unsimulated clamp reservoir. Their
    # sum alone is deliberately not a sixth conserved receiver inventory.
    bound=('AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK')
    assert math.fsum(actual[name] for name in bound)!=0.


def test_native_reporter_weights_and_fraction_are_distinct_from_activity():
    state=dict.fromkeys(receiver.STATE_NAMES,0.);state.update(AMPKAR=2.,ATP_pAMPK=3.)
    clamps=dict.fromkeys(receiver.CLAMP_NAMES,0.)
    parameters=dict.fromkeys(receiver.PARAMETER_NAMES,1.)
    parameters['kPP1']=0.
    assert receiver.rhs(state,clamps,parameters)['pAMPKAR']==0.
    state['AMP_pAMPK']=3.
    unweighted=receiver.rhs(state,clamps,parameters)['pAMPKAR']
    parameters['betaAMP']=2.
    assert receiver.rhs(state,clamps,parameters)['pAMPKAR']==2*unweighted
    assert receiver.reporter_fraction(state)==0.
    state['pAMPKAR']=2.
    assert receiver.reporter_fraction(state)==.5
    state['AMPKAR']=state['pAMPKAR']=0.
    with pytest.raises(ValueError):receiver.reporter_fraction(state)
    assert all(value==0 for value in receiver.rhs(dict.fromkeys(receiver.STATE_NAMES,0.),clamps,parameters).values())


def test_zero_coefficients_are_allowed_but_denominators_are_positive():
    state,clamps,parameters=manufactured_inputs()
    parameters={name:(1. if name in receiver.POSITIVE_PARAMETERS else 0.) for name in receiver.PARAMETER_NAMES}
    assert all(value==0 for value in receiver.rhs(state,clamps,parameters).values())
    for name in receiver.POSITIVE_PARAMETERS:
        with pytest.raises(ValueError):receiver.rhs(state,clamps,{**parameters,name:0.})


def test_invalid_scalars_keys_and_nonfinite_arithmetic_fail_without_clipping():
    state,clamps,parameters=manufactured_inputs()
    for mapping,index in ((state,0),(clamps,1),(parameters,2)):
        name=next(iter(mapping))
        for bad in (True,'1',complex(1),float('nan'),float('inf'),-1.):
            supplied=[state,clamps,parameters];supplied[index]={**mapping,name:bad}
            with pytest.raises(ValueError):receiver.rhs(*supplied)
        supplied=[state,clamps,parameters];supplied[index]={key:value for key,value in mapping.items() if key!=name}
        with pytest.raises(ValueError):receiver.rhs(*supplied)
        supplied[index]={**mapping,'unexpected':1.}
        with pytest.raises(ValueError):receiver.rhs(*supplied)
    with pytest.raises(ValueError):receiver.rhs({**state,'Ca':1e308},clamps,parameters)
    with pytest.raises(ValueError):receiver.reporter_fraction({**state,'AMPKAR':1e308,'pAMPKAR':1e308})


def test_manufactured_zero_faces_and_closed_test_grammar():
    state,clamps,parameters=manufactured_inputs()
    for name in receiver.STATE_NAMES:
        assert receiver.rhs({**state,name:0.},clamps,parameters)[name]>=0.
    for expression in ('f(1)','x[0]','x.real','x**1.5','x**5'):
        with pytest.raises(ValueError):arithmetic(ast.parse(expression,mode='eval').body,{'x':2.})
