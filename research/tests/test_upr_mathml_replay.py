"""Synthetic MathML semantics only; no native UPR file, engine or solver."""
import math
import xml.etree.ElementTree as ET
import pytest

from vhcell.upr_mathml_replay import MathML, MathMLError, SBMLExpressions

NS='http://www.w3.org/1998/Math/MathML'


def expr(body):return ET.fromstring(f'<math xmlns="{NS}">{body}</math>')
def ci(name):return f'<ci>{name}</ci>'
def cn(n):return f'<cn>{n}</cn>'
def op(name,*args):return '<apply><'+name+'/>'+''.join(args)+'</apply>'
def call(name,*args):return '<apply>'+ci(name)+''.join(args)+'</apply>'
def function(args,body):return expr('<lambda>'+''.join('<bvar>'+ci(n)+'</bvar>' for n in args)+body+'</lambda>')
def evaluate(body,values=None):return MathML().evaluate(expr(body),(values or {}).__getitem__)


def test_numeric_literals_nary_arithmetic_and_explicit_square_root():
    e='<cn type="e-notation">2<sep/>-3</cn>'
    root='<apply><root/><degree><cn type="integer">2</cn></degree>'+cn(9)+'</apply>'
    assert evaluate(op('plus',e,cn(1),root))==4.002
    assert evaluate(op('minus',cn(2)))==-2
    assert evaluate(op('divide',op('times',cn(3),cn(4)),op('power',cn(2),cn(2))))==3


def test_piecewise_is_lazy_and_conditions_keep_boolean_semantics():
    body='<piecewise><piece>'+cn(7)+op('eq',cn(0),cn(0))+'</piece><otherwise>'+op('divide',cn(1),cn(0))+'</otherwise></piecewise>'
    assert evaluate(body)==7
    bad='<piecewise><piece>'+cn(7)+cn(1)+'</piece><otherwise>'+cn(0)+'</otherwise></piecewise>'
    with pytest.raises(MathMLError):evaluate(bad)
    assert evaluate(op('and',op('eq',cn(0),cn(1)),op('eq',op('divide',cn(1),cn(0)),cn(1)))) is False


def test_function_formals_shadow_globals_and_nested_calls_are_lexical():
    engine=MathML({'inc':function(['x'],op('plus',ci('x'),cn(1))),
        'outer':function(['x'],call('inc',op('times',ci('x'),cn(2))))})
    env={'x':100.,'J':99.}
    assert engine.evaluate(expr(call('outer',cn(3))),env.__getitem__)==7
    assert env=={'x':100.,'J':99.}


def test_formals_are_not_dynamically_captured_from_another_function():
    # A function cannot silently use a caller's or model's same-named global.
    with pytest.raises(MathMLError):
        MathML({'bad':function(['x'],op('plus',ci('x'),ci('J')))})


def test_wrong_arity_duplicate_formals_recursion_and_unknown_calls_reject():
    engine=MathML({'inc':function(['x'],op('plus',ci('x'),cn(1)))})
    with pytest.raises(MathMLError):engine.evaluate(expr(call('inc',cn(1),cn(2))),{}.__getitem__)
    with pytest.raises(MathMLError):MathML({'bad':function(['x','x'],ci('x'))})
    with pytest.raises(MathMLError):MathML({'a':function(['x'],call('b',ci('x'))),'b':function(['x'],call('a',ci('x')))})
    with pytest.raises(MathMLError):evaluate(call('unknown',cn(1)))


@pytest.mark.parametrize('body',[op('divide',cn(1),cn(0)),
    '<apply><root/><degree>'+cn(2)+'</degree>'+cn(-1)+'</apply>',
    op('power',cn(-1),cn(.5)),op('power',cn(1e300),cn(2)),cn('NaN'),'<apply><sin/>'+cn(0)+'</apply>'])
def test_invalid_active_domains_are_not_clipped_or_silently_extended(body):
    with pytest.raises(MathMLError):evaluate(body)


def sbml(rules=None,functions='',reaction=None,extra=''):
    rules=rules or {'a':op('times',cn(2),ci('x')),'b':op('plus',ci('a'),cn(2))}
    reaction=reaction or op('plus',ci('b'),ci('x'))
    return '<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4"><model id="synthetic">'+\
        '<listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>'+\
        '<listOfSpecies><species id="x" compartment="cell" initialAmount="0" hasOnlySubstanceUnits="true"/></listOfSpecies>'+\
        '<listOfParameters><parameter id="a" value="0" constant="false"/><parameter id="b" value="0" constant="false"/>'+\
        '<parameter id="gain" value="1" constant="true"/></listOfParameters>'+functions+\
        '<listOfRules>'+''.join('<assignmentRule variable="'+n+'">'+ET.tostring(expr(v),encoding='unicode')+'</assignmentRule>' for n,v in rules.items())+'</listOfRules>'+\
        '<listOfReactions><reaction id="birth"><listOfProducts><speciesReference species="x" stoichiometry="1"/></listOfProducts>'+\
        '<kineticLaw>'+ET.tostring(expr(reaction),encoding='unicode')+'</kineticLaw></reaction></listOfReactions>'+extra+'</model></sbml>'


def test_forward_assignment_rules_override_stored_zero_values():
    model=SBMLExpressions(sbml(rules={'b':op('plus',ci('a'),cn(2)),'a':op('times',cn(2),ci('x'))}))
    state={'x':3.};assign,rates=model.evaluate(state)
    assert assign=={'b':8.,'a':6.} and rates=={'birth':11.}
    assert model.initial_species=={'x':0.} and state=={'x':3.}
    assert model.stoichiometry=={'birth':{'x':1.}}


def test_only_constant_parameter_overrides_and_complete_state_inputs_allowed():
    model=SBMLExpressions(sbml(reaction=op('times',ci('gain'),ci('b'))))
    assert model.evaluate({'x':3.},overrides={'gain':4.})[1]=={'birth':32.}
    for values,override in [({},{}),({'x':3.,'a':99.},{}),({'x':math.nan},{}),({'x':True},{}),
                            ({'x':3.},{'a':99.}),({'x':3.},{'cell':4.}),({'x':3.},{'missing':1.}),({'x':3.},{'gain':math.inf})]:
        with pytest.raises(MathMLError):model.evaluate(values,overrides=override)


def test_assignment_cycles_unknown_symbols_and_unsupported_state_updates_reject():
    with pytest.raises(MathMLError):SBMLExpressions(sbml(rules={'a':ci('b'),'b':ci('a')}))
    with pytest.raises(MathMLError):SBMLExpressions(sbml(reaction=ci('missing')))
    with pytest.raises(MathMLError):SBMLExpressions(sbml(extra='<listOfEvents><event id="not_supported"/></listOfEvents>'))
    with pytest.raises(MathMLError):SBMLExpressions(sbml(extra='<listOfInitialAssignments><initialAssignment symbol="x"/></listOfInitialAssignments>'))


def test_function_calls_inside_rule_dependencies_use_the_actual_arguments():
    definition='<listOfFunctionDefinitions><functionDefinition id="square">'+ET.tostring(function(['x'],op('power',ci('x'),cn(2))),encoding='unicode')+'</functionDefinition></listOfFunctionDefinitions>'
    model=SBMLExpressions(sbml(rules={'a':call('square',ci('x')),'b':op('plus',ci('a'),cn(2))},functions=definition))
    assert model.evaluate({'x':3.})==({'a':9.,'b':11.},{'birth':14.})
