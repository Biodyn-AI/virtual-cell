"""Pure XML arithmetic tests; no RoadRunner/JIT/model simulation."""
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from vhcell.rbc_numerics import evaluate_math, parse_source, replay_rates, concentration_rhs, comparison_error

M='http://www.w3.org/1998/Math/MathML'

def math(text):return ET.fromstring('<math xmlns="'+M+'">'+text+'</math>')


def test_content_math_and_cancellation_activity_are_independent_of_solver():
    node=math('<apply><minus/><apply><times/><ci>k</ci><ci>A</ci></apply><cn>6</cn></apply>')
    value,activity=evaluate_math(node,{'k':2.0,'A':3.0})
    assert value==0 and activity==12
    node=math('<apply><divide/><apply><power/><ci>A</ci><cn>2</cn></apply><cn>2</cn></apply>')
    assert evaluate_math(node,{'A':4.0})==(8.0,8.0)


@pytest.mark.parametrize('body',['<mrow><ci>A</ci></mrow>','<apply><sin/><ci>A</ci></apply>','<ci>missing</ci>','<cn>NaN</cn>'])
def test_unsupported_or_nonfinite_math_is_rejected(body):
    with pytest.raises(ValueError):evaluate_math(math(body),{'A':1.0})


def source():
    return b'''<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"><model id="toy">
<listOfCompartments><compartment id="c" size="2" constant="true"/><compartment id="e" size="5" constant="true"/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialConcentration="3" boundaryCondition="false" constant="false"/><species id="B" compartment="e" initialConcentration="1" boundaryCondition="false" constant="false"/><species id="Q" compartment="e" initialConcentration="4" boundaryCondition="true" constant="true"/></listOfSpecies>
<listOfParameters><parameter id="k" value="0.5" constant="true"/><parameter id="unused" value="INF" constant="true"/></listOfParameters>
<listOfReactions><reaction id="r" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>k</ci><ci>A</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>'''


def test_unequal_volume_transport_uses_extent_over_target_volume():
    model=parse_source(source());rates,activity=replay_rates(model,{'A':3.0,'B':1.0})
    assert rates.tolist()==[3.0] and activity.tolist()==[3.0]
    rhs,gross=concentration_rhs(model,rates,activity,['A','B'])
    np.testing.assert_array_equal(rhs,[-1.5,.6]);np.testing.assert_array_equal(gross,[1.5,.6])
    assert 2*rhs[0]+5*rhs[1]==0
    assert model['boundary']==['Q']


@pytest.mark.parametrize('old,new',[(b'constant="true"',b'constant="false"'),(b'value="0.5"',b'value="NaN"'),(b'<ci>k</ci>',b'<ci>r</ci>'),(b'</model>',b'<listOfRules><assignmentRule variable="A"/></listOfRules></model>')])
def test_hidden_dependencies_and_unsafe_source_constructs_are_rejected(old,new):
    with pytest.raises(ValueError):parse_source(source().replace(old,new,1))


def test_comparison_requires_equal_grid_shapes_and_finite_values():
    t=np.array([0.,1.]);a=np.array([[1.,2.],[2.,3.]])
    assert comparison_error(t,a,t,a,atol=1e-12,rtol=1e-5)==0
    with pytest.raises(ValueError):comparison_error(t,a,t+.1,a,atol=1e-12,rtol=1e-5)
    with pytest.raises(ValueError):comparison_error(t,a,t,a[:1],atol=1e-12,rtol=1e-5)
    bad=a.copy();bad[0,0]=np.nan
    with pytest.raises(ValueError):comparison_error(t,a,t,bad,atol=1e-12,rtol=1e-5)


def test_boundary_rows_are_clamped_in_concentration_rhs():
    model=parse_source(source())
    model['stoichiometry']['r']['Q']=-1.0
    rhs,gross=concentration_rhs(model,np.array([3.]),np.array([3.]),['Q'])
    assert rhs.tolist()==[0.] and gross.tolist()==[0.]
