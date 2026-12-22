"""Manufactured SBML only; no primary source, initializers or rates loaded."""
import hashlib
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('positivity_fixture',ROOT/'scripts/audit_source_positivity_v1.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


def cn(value):return '<cn>'+str(value)+'</cn>'
def ci(name):return '<ci>'+name+'</ci>'
def op(name,*args):return '<apply><'+name+'/>'+''.join(args)+'</apply>'


def fixture(law=None, *, reactants=(('x','1'),),products=(('y','1'),),initial='0',extra='',parameter='2',volume='3'):
    species=''.join('<species id="'+name+'" compartment="V" initialConcentration="'+value+'" boundaryCondition="false" constant="false" hasOnlySubstanceUnits="false"/>'
                    for name,value in [('x',initial),('y','1')])
    def refs(kind,rows):return '<listOf'+kind+'>'+''.join('<speciesReference species="'+name+'" stoichiometry="'+s+'" constant="true"/>'for name,s in rows)+'</listOf'+kind+'>'
    law=law or op('times',ci('k'),ci('x'))
    return ('<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"><model id="tiny">'
       '<listOfCompartments><compartment id="V" size="'+volume+'" constant="true"/></listOfCompartments>'
       '<listOfSpecies>'+species+'</listOfSpecies><listOfParameters><parameter id="k" value="'+parameter+'" constant="true"/></listOfParameters>'
       '<listOfReactions><reaction id="r" reversible="true">'+refs('Reactants',reactants)+refs('Products',products)+
       '<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">'+law+'</math></kineticLaw></reaction></listOfReactions>'+extra+'</model></sbml>').encode()


def prove(xml):return w.prove_orthant(xml,hashlib.sha256(xml).hexdigest(),w.COEFFICIENT_CONVENTION)


def test_mass_action_and_reversible_boundary_substitution_prove_both_rows():
    for law in (op('times',ci('k'),ci('x')),op('minus',op('times',ci('k'),ci('x')),ci('y'))):
        r=prove(fixture(law));assert r['passed'] and r['structural_quasipositivity_proved']
        assert r['proved_boundary_indices']==[0,1] and r['all_rate_domains_proved']
        assert not r['actual_entry_nonnegative_verified'] and not r['EIF4E_continuation_assumption_removed']
        assert not r['full_network_positivity_claimed']


def test_constant_boundary_sink_is_a_concrete_negative_not_clipped():
    r=prove(fixture(ci('k')))
    assert not r['passed'] and r['unproved_boundary_indices']==[0]
    assert r['reason_counts']['negative_boundary']==1


def test_duplicate_stoichiometry_is_summed_before_multiplication():
    r=prove(fixture(ci('k'),reactants=(('x','1'),('x','1')),products=(('x','2'),)))
    assert r['passed'] and r['counts']['zero_net_references_after_summing']==1
    altered=prove(fixture(ci('k'),reactants=(('x','1'),('x','1')),products=(('x','1'),)))
    assert not altered['passed']
    # Binary-valued source primitives do not inherit decimal .1+.2=.3.
    binary=prove(fixture(ci('k'),reactants=(('x','0.1'),('x','0.2')),products=(('x','0.3'),)))
    assert not binary['passed'] and binary['counts']['zero_net_references_after_summing']==0


def test_negative_parameter_reverses_the_consumption_sign():
    r=prove(fixture(ci('k'),parameter='-2'))
    assert not r['passed'] and r['negative_fixed_parameter_ids']==['k']
    assert 1 in r['unproved_boundary_indices']
    # A negative reversible transfer proportional to its new substrate can
    # still be quasipositive; fixed-negative parameters are not blanket bans.
    assert prove(fixture(op('times',ci('k'),ci('y')),parameter='-2'))['passed']


@pytest.mark.parametrize('law',[
    op('times',cn(0),op('divide',cn(1),ci('x'))),
    op('divide',ci('x'),ci('y')),
    op('divide',ci('x'),op('minus',cn(1),ci('x'))),
    op('log',op('plus',cn(1),ci('x'))),
    op('power',ci('x'),cn('-1')),
    op('power',ci('x'),cn('0.5')),
    op('power',ci('x'),cn('0')),
    ci('not_a_source_symbol')])
def test_undefined_or_unsupported_subtrees_remain_unproved_even_times_zero(law):
    r=prove(fixture(law));assert not r['passed'] and not r['all_rate_domains_proved']
    assert r['rate_domain_unproved_reaction_indices']==[0]


def test_positive_denominator_and_even_power_have_nonnegative_domain():
    law=op('divide',op('power',ci('x'),cn(4)),op('plus',ci('k'),ci('y')))
    r=prove(fixture(law));assert r['passed']


@pytest.mark.parametrize('extra',[
 '<listOfRules><assignmentRule variable="x"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0</cn></math></assignmentRule></listOfRules>',
 '<listOfEvents><event id="hidden"/></listOfEvents>',
 '<listOfInitialAssignments><initialAssignment symbol="x"/></listOfInitialAssignments>',
 '<listOfFunctionDefinitions><functionDefinition id="hidden"/></listOfFunctionDefinitions>'])
def test_hidden_global_dynamics_block_a_full_structural_claim(extra):
    r=prove(fixture(extra=extra));assert not r['passed'] and r['global_issue_codes']


def test_local_parameter_shadow_and_dynamic_volume_are_not_silently_ignored():
    xml=fixture().replace(b'<kineticLaw>',b'<kineticLaw><listOfLocalParameters><localParameter id="k" value="-2"/></listOfLocalParameters>')
    assert not prove(xml)['all_rate_domains_proved']
    xml=fixture().replace(b'size="3" constant="true"',b'size="3" constant="false"')
    assert not prove(xml)['passed']
    assert not prove(fixture(volume='0'))['passed']


def test_conversion_factor_must_be_a_fixed_positive_parameter():
    for conversion in ('V','missing'):
        xml=fixture().replace(b'<model id="tiny">',('<model id="tiny" conversionFactor="'+conversion+'">').encode())
        assert not prove(xml)['passed']


def test_nominal_initial_and_actual_entry_are_distinct():
    r=prove(fixture(initial='-0.1'))
    assert r['structural_quasipositivity_proved'] and not r['passed']
    assert not r['nominal_source_initial_nonnegative'] and not r['binary_source_initial_nonnegative']
    assert r['negative_or_unresolved_initial_species_indices']==[0]
    assert not r['actual_entry_nonnegative_verified']


def test_boundary_species_is_a_fixed_input_not_a_reaction_updated_row():
    xml=fixture().replace(b'id="y" compartment',b'id="y" compartment').replace(b'initialConcentration="1" boundaryCondition="false"',b'initialConcentration="1" boundaryCondition="true"')
    r=prove(xml);assert r['dynamic_species_count']==1 and r['boundary_species_count']==1 and r['passed']
    assert not prove(xml.replace(b'initialConcentration="1"',b'initialConcentration="-1"'))['passed']


def test_stoichiometry_math_and_mutable_references_remain_unproved():
    for change in ('mutable','math'):
        model=ET.fromstring(fixture());reference=next(x for x in model.iter()if x.tag.rsplit('}',1)[-1]=='speciesReference')
        if change=='mutable':reference.set('constant','false')
        else:ET.SubElement(reference,'stoichiometryMath')
        report=prove(ET.tostring(model))
        assert not report['passed'] and report['proved_boundary_indices']==[]


def test_foreign_MathML_and_operator_children_are_not_ignored():
    law=op('times',ci('k'),ci('x'))
    for replacement in ('<times><divide/></times>','<times xmlns="urn:other"/>'):
        xml=fixture(law.replace('<times/>',replacement))
        assert not prove(xml)['all_rate_domains_proved']
    assert not prove(fixture('<cn type="e-notation">1<sep xmlns="urn:other"/>-3</cn>'))['all_rate_domains_proved']
    assert not prove(fixture('<cn type="e-notation">1<sep>unexpected</sep>-3</cn>'))['all_rate_domains_proved']


def test_unhandled_model_extension_cannot_hide_new_dynamics():
    r=prove(fixture(extra='<listOfSubmodels xmlns="urn:unhandled-package"><submodel id="other"/></listOfSubmodels>'))
    assert not r['passed'] and r['global_issue_codes'] and not r['proved_boundary_indices']


@pytest.mark.parametrize('needle',[b'<listOfReactions>',b'<listOfParameters>',b'<species id="x"'])
def test_foreign_namespace_core_lookalikes_are_not_sbml_dynamics(needle):
    replacement=needle[:-1]+b' xmlns="urn:other">'if needle.endswith(b'>')else needle+b' xmlns="urn:other"'
    xml=fixture().replace(needle,replacement,1)
    report=prove(xml)
    assert not report['passed'] and 'unsupported_core_namespace'in report['global_issue_codes']


def test_binary_primitive_ledger_is_exact_and_reproducible():
    xml=fixture(parameter='0.1',volume='0.3');a=prove(xml);b=prove(xml)
    assert a==b and a['canonical_proof_ledger_sha256']==b['canonical_proof_ledger_sha256']
    assert a['runtime_constant_contract']['parameter_count']==1
    assert a['primitive_interpretation']==w.COEFFICIENT_CONVENTION
    assert a['audit_completed'] and a['no_native_rate_or_trajectory_evaluation']
    with pytest.raises(ValueError):w.prove_orthant(xml,'0'*64,w.COEFFICIENT_CONVENTION)
    with pytest.raises(ValueError):w.prove_orthant(xml,hashlib.sha256(xml).hexdigest(),'decimal-only')


def test_profile_and_contracts_do_not_parse_primary_source(monkeypatch):
    monkeypatch.setattr(w.ET,'fromstring',lambda *a:pytest.fail('No actual source activation'))
    p={**w.profile_contract(),'status':'DRAFT','metadata_contract_sha256':'a'*64,
       'input_sha256':dict.fromkeys(w.INPUTS,'b'*64),'phase_files':list(w.PHASE_FILES),'approval_sha256':{}}
    w.require_plan(p,frozen=False)
    with pytest.raises(ValueError):w.require_plan(p)


def test_count_descriptor_is_bound_to_existing_same_source_metadata(monkeypatch):
    binding={'parameter_count':3484,'compartment_count':4,'ordered_runtime_constants_sha256':'9d12dd508eec1898a0e7ad712487fdecd54ea08bd5c6d0f63578aeaaa1672bab','passed':True}
    count={'model_sha256':w.FIXED_PINS[w.SOURCE],'species_count':1196,'reaction_count':2998}
    monkeypatch.setattr(w,'verify_map',lambda *a:None)
    monkeypatch.setattr(w,'read',lambda path:count if str(path).endswith(w.COUNT_EVIDENCE)else{'runtime_constant_binding':binding})
    monkeypatch.setattr(w.ET,'fromstring',lambda *a:pytest.fail('No primary classification'))
    assert w.contracts()['expected_reactions']==2998
    count['model_sha256']='0'*64
    with pytest.raises(ValueError):w.contracts()


def test_late_guard_failure_retains_bounded_false_result(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'ROOT',tmp_path);(tmp_path/'results').mkdir()
    p={**w.profile_contract(),'status':'FROZEN','metadata_contract_sha256':'a'*64,'input_sha256':{},'phase_files':list(w.PHASE_FILES),'approval_sha256':{}}
    monkeypatch.setattr(w,'read',lambda *a:p);monkeypatch.setattr(w,'require_plan',lambda *a,**k:None)
    monkeypatch.setattr(w,'authenticate',lambda *a:None);monkeypatch.setattr(w,'digest',lambda *a:'a'*64)
    monkeypatch.setattr(w,'audit_inputs',lambda *a:{'passed':True})
    monkeypatch.setattr(w.os,'sched_setaffinity',lambda *a:None,raising=False)
    monkeypatch.setattr(w.resource,'setrlimit',lambda *a:None);calls=[]
    def resources(*a,**k):
        calls.append(1)
        if len(calls)>1:raise ValueError('late floor')
        return {}
    monkeypatch.setattr(w,'resources',resources)
    assert w.run('fixture','a'*64)==1 and len(calls)==2
    r=json.loads((tmp_path/w.RESULT).read_text());assert not r['passed'] and r['failure']['message']=='late floor'
    with pytest.raises(FileExistsError):w.run('fixture','a'*64)
