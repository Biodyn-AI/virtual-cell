"""Manufactured relative-domain cones and entry arrays; no source activation."""
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('cone_fixture',ROOT/'scripts/audit_source_invariant_cone_v1.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


def ci(name):return '<ci>'+name+'</ci>'
def cn(value):return '<cn>'+str(value)+'</cn>'
def op(name,*args):return '<apply><'+name+'/>'+''.join(args)+'</apply>'


def fixture(reactions=None,extra=''):
    names=['EIF4E','complex','partner','external'];rows=[]
    if reactions is None:
        reactions=[('bind',[('EIF4E','1'),('partner','1')],[('complex','1')],op('times',ci('EIF4E'),ci('partner'),ci('V'))),
          ('release',[('complex','1')],[('EIF4E','1'),('partner','1')],op('times',ci('k'),ci('complex'),ci('V'))),
          ('growth',[],[('EIF4E','1')],op('divide',op('times',ci('EIF4E'),ci('external')),op('plus',cn(100),ci('EIF4E'))))]
    for name,left,right,law in reactions:
        def refs(tag,entries):return '<listOf'+tag+'>'+''.join('<speciesReference species="'+s+'" stoichiometry="'+k+'" constant="true"/>'for s,k in entries)+'</listOf'+tag+'>'
        rows.append('<reaction id="'+name+'">'+refs('Reactants',left)+refs('Products',right)+'<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">'+law+'</math></kineticLaw></reaction>')
    xml=('<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"><model id="toy">'
      '<listOfCompartments><compartment id="V" size="2" constant="true"/></listOfCompartments><listOfSpecies>'+''.join(
      '<species id="'+s+'" compartment="V" initialConcentration="1" constant="false" boundaryCondition="false" hasOnlySubstanceUnits="false"/>'for s in names)+
      '</listOfSpecies><listOfParameters><parameter id="k" value="0.1" constant="true"/></listOfParameters><listOfReactions>'+''.join(rows)+
      '</listOfReactions>'+extra+'</model></sbml>').encode()
    return xml,names


def member_record(xml,names,indices):
    return {'schema':'source_invariant_cone_members_v1','candidate_only':True,'source_sha256':hashlib.sha256(xml).hexdigest(),
       'selected_species_count':len(indices),'source_indices':indices,'selected_id_order_sha256':w.contract_digest([names[i]for i in indices])}


def certify(xml,names,indices):return w.certify_faces(xml,member_record(xml,names,indices),hashlib.sha256(xml).hexdigest())


def test_closed_binding_cone_allows_signed_external_coefficient_but_not_missing_partner():
    xml,names=fixture();r=certify(xml,names,[0,1,2])
    assert r['structural_cone_proved'] and r['failed_face_indices']==[]
    assert r['selected_species_count']==3 and r['unselected_coordinates_arbitrary_real']
    assert r['regular_source_continuation_required'] and not r['global_definedness_proved']
    assert not r['full_orthant_positivity_claimed'] and not r['actual_entry_verified']
    bad=certify(xml,names,[0,1]);assert not bad['structural_cone_proved'] and bad['failed_face_indices']==[1]


def test_nonzero_unselected_influx_cannot_be_called_nonnegative():
    xml,names=fixture([('bad',[],[('EIF4E','1')],ci('external'))])
    r=certify(xml,names,[0]);assert not r['structural_cone_proved']
    assert r['failed_face_indices']==[0]


def test_even_power_is_nonnegative_for_arbitrary_real_external_coordinate():
    for exponent,expected in [(4,True),(3,False)]:
        power=op('power',ci('external'),cn(exponent))
        law=op('divide',power,op('plus',cn(1),op('power',ci('external'),cn(4))))
        xml,names=fixture([('birth',[],[('EIF4E','1')],law)])
        assert certify(xml,names,[0])['structural_cone_proved']is expected


def test_zero_face_terms_keep_original_domain_obligations_without_defining_poles():
    law=op('divide',ci('EIF4E'),ci('external'))
    xml,names=fixture([('growth',[],[('EIF4E','1')],law)])
    r=certify(xml,names,[0]);assert r['structural_cone_proved']
    assert r['original_domain_predicate_count']==1 and r['regular_source_continuation_required']
    assert not r['global_definedness_proved']
    # All original ASTs must be supported, even an unused net-zero reaction.
    law=op('times',cn(0),op('divide',cn(1),cn(0)))
    xml,names=fixture([('empty', [('EIF4E','1')],[('EIF4E','1')],law)])
    r=certify(xml,names,[0]);assert not r['structural_cone_proved'] and not r['all_original_grammar_proved']


def test_nonzero_quotient_still_needs_its_denominator_sign():
    xml,names=fixture([('birth',[],[('EIF4E','1')],op('divide',cn(1),ci('external')))])
    assert not certify(xml,names,[0])['structural_cone_proved']


@pytest.mark.parametrize('law',[op('log',ci('external')),op('power',ci('external'),cn('0.5')),op('power',ci('external'),ci('partner'))])
def test_unknown_grammar_cannot_hide_in_a_zero_product(law):
    xml,names=fixture([('birth',[],[('EIF4E','1')],op('times',cn(0),law))])
    r=certify(xml,names,[0]);assert not r['all_original_grammar_proved'] and not r['structural_cone_proved']


def test_duplicate_stoichiometry_uses_exact_binary_primitive_sum():
    xml,names=fixture([('netzero',[('EIF4E','1'),('EIF4E','1')],[('EIF4E','2')],cn(1))])
    assert certify(xml,names,[0])['structural_cone_proved']
    xml,names=fixture([('binary',[('EIF4E','0.1'),('EIF4E','0.2')],[('EIF4E','0.3')],cn(1))])
    assert not certify(xml,names,[0])['structural_cone_proved']


def test_global_changes_and_foreign_core_are_not_silently_accepted():
    for extra in ('<listOfEvents><event id="hidden"/></listOfEvents>','<listOfSubmodels xmlns="urn:other"/>'):
        xml,names=fixture(extra=extra);assert not certify(xml,names,[0,1,2])['structural_cone_proved']
    xml,names=fixture();xml=xml.replace(b'<listOfReactions>',b'<listOfReactions xmlns="urn:other">')
    assert not certify(xml,names,[0,1,2])['structural_cone_proved']


def test_literal_member_identity_and_order_are_required():
    xml,names=fixture();m=member_record(xml,names,[0,1,2])
    for field,value in [('candidate_only',False),('source_indices',[1,0,2]),('source_indices',[0,0,2]),('source_indices',[True,1,2]),
                       ('selected_id_order_sha256','0'*64),('source_sha256','0'*64)]:
        bad={**m,field:value}
        with pytest.raises(ValueError):w.certify_faces(xml,bad,hashlib.sha256(xml).hexdigest())
    assert w.certify_faces(xml,m,hashlib.sha256(xml).hexdigest())==w.certify_faces(xml,m,hashlib.sha256(xml).hexdigest())


def test_profile_is_lazy_and_requires_full_frozen_gate(monkeypatch):
    monkeypatch.setattr(w,'certify_faces',lambda *a,**k:pytest.fail('No actual proof'))
    monkeypatch.setattr(w.np,'load',lambda *a,**k:pytest.fail('No actual anchors'))
    p={**w.profile_contract(),'status':'DRAFT','metadata_contract_sha256':'a'*64,'input_sha256':dict.fromkeys(w.INPUTS,'b'*64),
       'phase_files':list(w.PHASE_FILES),'approval_sha256':{}}
    w.require_plan(p,frozen=False)
    with pytest.raises(ValueError):w.require_plan(p)


def entry_fixture():
    _,source_ids=fixture();selected=source_ids[:3]
    events=[{'name':'toy_RNA'}];native=['external','partner','EIF4E','complex']
    full=native+['cumulative_toy_RNA_birth_reference']
    conditions=[{'name':case,'rtol':1e-7 if i==0 else 1e-9}for i,case in enumerate(w.CASES)]
    expected={'protocol_sha256':'a'*64,'input_sha256':{'held':'b'*64},'source_sha256':'c'*64,
        'events':events,'times':[0.,1.],'conditions':conditions,'runtime_constants':{'passed':True,'digest':'d'*64}}
    recorded={'protocol_sha256':expected['protocol_sha256'],'input_sha256':expected['input_sha256'],
        'source_sha256':expected['source_sha256'],'events':events,'times':expected['times'],'species':full,
        'cases':{c['name']:{'condition':c,'reference_time':0.,'entry_level':'original full Q0/D',
            'runtime_constants':expected['runtime_constants']}for c in conditions}}
    raw=np.array([-4.,2.,1.,3.,0.],dtype='<f8');scales=np.array([2.,4.,8.,16.,1.],dtype='<f8')
    arrays={case:{'constructor_C0':raw.copy(),'scales':scales.copy(),'solver_Q0':raw*scales,'entry_C0':(raw*scales)/scales}for case in w.CASES}
    return arrays,recorded,source_ids,selected,expected


def test_actual_entries_map_by_ID_and_allow_negative_unselected_coordinates():
    args=entry_fixture();r=w.verify_entry_pair(*args)
    assert r['actual_entry_verified'] and r['selected_species_count']==3
    assert r['both_cases_all4anchors_bit_identical'] and not r['original_six_case_initializers_certified']
    assert r['selected_native_positions_sha256']==w.contract_digest([2,3,1])
    assert all(c['all_selected_nonnegative']for c in r['cases'].values())
    assert args[0][w.CASES[0]]['entry_C0'][0]<0


def test_selected_negative_is_not_hidden_by_valid_amount_roundtrip():
    arrays,recorded,source_ids,selected,expected=entry_fixture()
    for values in arrays.values():
        values['constructor_C0'][2]=-1.
        values['solver_Q0']=values['constructor_C0']*values['scales']
        values['entry_C0']=values['solver_Q0']/values['scales']
    with pytest.raises(ValueError):w.verify_entry_pair(arrays,recorded,source_ids,selected,expected)


@pytest.mark.parametrize('mutation',['complex','nonfinite','zero_scale','Q0bit','entrybit','pairbit','missing_ID','counter_ID','condition','runtime'])
def test_entry_type_bits_order_and_provenance_fail_closed(mutation):
    arrays,recorded,source_ids,selected,expected=entry_fixture();first=arrays[w.CASES[0]]
    if mutation=='complex':first['constructor_C0']=first['constructor_C0'].astype(complex)
    elif mutation=='nonfinite':first['entry_C0'][0]=np.nan
    elif mutation=='zero_scale':first['scales'][0]=0.
    elif mutation=='Q0bit':first['solver_Q0'][0]=np.nextafter(first['solver_Q0'][0],np.inf)
    elif mutation=='entrybit':first['entry_C0'][0]=np.nextafter(first['entry_C0'][0],np.inf)
    elif mutation=='pairbit':
        second=arrays[w.CASES[1]];second['constructor_C0'][1]=np.nextafter(second['constructor_C0'][1],np.inf)
        second['solver_Q0']=second['constructor_C0']*second['scales'];second['entry_C0']=second['solver_Q0']/second['scales']
    elif mutation=='missing_ID':recorded['species'][0]='missing'
    elif mutation=='counter_ID':recorded['species'][-1]='not_the_counter'
    elif mutation=='condition':recorded['cases'][w.CASES[0]]['condition']={'name':w.CASES[0],'rtol':1e-2}
    else:recorded['cases'][w.CASES[0]]['runtime_constants']={'passed':True,'digest':'wrong'}
    with pytest.raises(ValueError):w.verify_entry_pair(arrays,recorded,source_ids,selected,expected)


def test_whole_private_auth_hashes_opaque_members_without_interpreting(tmp_path,monkeypatch):
    prefix=tmp_path/'journal';prefix.mkdir(mode=0o700);expected={}
    monkeypatch.setattr(w.np,'load',lambda *a,**k:pytest.fail('Opaque authentication cannot load arrays'))
    for name in w.private_names():
        p=prefix/name;p.write_bytes(b'opaque');p.chmod(0o600);s=p.stat()
        expected[name]={'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'sha256':w.digest(p)}
    assert len(w.authenticate_private(prefix,expected))==25
    p=prefix/(w.CASES[0]+'_birth_rates.npy');p.write_bytes(b'changed')
    with pytest.raises(ValueError):w.authenticate_private(prefix,expected)


def test_reader_interprets_exactly_eight_entries_and_metadata(tmp_path,monkeypatch):
    arrays,recorded,source_ids,selected,expected=entry_fixture();calls=[]
    monkeypatch.setattr(w,'PRIVATE',tmp_path)
    monkeypatch.setattr(w,'read',lambda p:recorded if Path(p).name=='metadata.json'else pytest.fail('Unexpected JSON'))
    by_name={case+'_'+field+'.npy':value for case,fields in arrays.items()for field,value in fields.items()}
    def load(path,allow_pickle):
        assert allow_pickle is False;calls.append(Path(path).name);return by_name[Path(path).name]
    monkeypatch.setattr(w.np,'load',load)
    r=w.read_entries({'expected_capture':expected},source_ids,selected)
    assert r['actual_entry_verified'] and len(calls)==8 and set(calls)==set(by_name)


def test_final_whole_journal_check_survives_an_entry_gate_failure(tmp_path,monkeypatch):
    xml,names=fixture();(tmp_path/'data/sparced/jupyter_notebooks').mkdir(parents=True)
    (tmp_path/w.SOURCE).write_bytes(xml);monkeypatch.setattr(w,'ROOT',tmp_path)
    metadata={'members':member_record(xml,names,[0,1,2]),'private_journal':{'inventory':{}},'expected_capture':{'runtime_constants':{'passed':True}}}
    monkeypatch.setattr(w,'contracts',lambda:metadata)
    monkeypatch.setattr(w,'certify_faces',lambda *a:{'source_species_count':1196,'source_reaction_count':2998,'selected_species_count':951,
        'selected_id_order_sha256':w.MEMBER_ID_SHA,'runtime_constant_binding':{'passed':True},'structural_cone_proved':True})
    calls=[];monkeypatch.setattr(w,'authenticate_private',lambda *a:calls.append('auth')or{})
    def failed(*a):calls.append('read');raise ValueError('negative selected entry')
    monkeypatch.setattr(w,'read_entries',failed)
    r=w.audit_inputs({'metadata_contract_sha256':w.contract_digest(metadata)})
    assert calls==['auth','read','auth'] and r['audit_completed'] and not r['passed']
    assert r['proof']['structural_cone_proved'] and not r['entry_verification']['actual_entry_verified']


@pytest.mark.parametrize('late_failure',[True,False])
def test_false_math_or_late_resource_failure_keeps_exclusive_bounded_result(tmp_path,monkeypatch,late_failure):
    monkeypatch.setattr(w,'ROOT',tmp_path);(tmp_path/'results').mkdir()
    p={**w.profile_contract(),'status':'FROZEN','metadata_contract_sha256':'a'*64,'input_sha256':{},
       'approval_sha256':{},'phase_files':list(w.PHASE_FILES)}
    monkeypatch.setattr(w,'read',lambda *a:p);monkeypatch.setattr(w,'require_plan',lambda *a,**k:None)
    monkeypatch.setattr(w,'authenticate',lambda *a:None);monkeypatch.setattr(w,'digest',lambda *a:'a'*64)
    monkeypatch.setattr(w,'audit_inputs',lambda *a:{'audit_completed':True,'passed':late_failure,'proof':{'structural_cone_proved':False}})
    monkeypatch.setattr(w.os,'sched_setaffinity',lambda *a:None,raising=False);monkeypatch.setattr(w.resource,'setrlimit',lambda *a:None)
    calls=[]
    def resource_guard(*a,**k):
        calls.append(1)
        if late_failure and len(calls)>1:raise ValueError('late floor')
        return {}
    monkeypatch.setattr(w,'resources',resource_guard)
    assert w.run('fake','a'*64)==1 and len(calls)==2
    result=json.loads((tmp_path/w.RESULT).read_text());assert not result['passed'] and result['audit_completed']
    assert result['proof']['structural_cone_proved']is False
    assert (result['failure']is not None)is late_failure
    with pytest.raises(FileExistsError):w.run('fake','a'*64)
