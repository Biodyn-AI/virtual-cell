"""Numerical/protocol contracts for the pinned Huh7.5 native SBML adapter."""

import numpy as np
import pytest

from vhcell.interferon import compare_states, decode_sbml, read_protocol, simulate_native

SEDML = '''<sedML xmlns="http://sed-ml.org/sed-ml/level1/version4">
<listOfModels><model id="model" source="Kok2020.xml" language="urn:sedml:language:sbml"/></listOfModels>
<listOfSimulations><uniformTimeCourse id="sim1" initialTime="0" outputStartTime="0" outputEndTime="24" numberOfSteps="1000"><algorithm kisaoID="KISAO_0000694"/></uniformTimeCourse></listOfSimulations>
<listOfTasks><task id="task1" modelReference="model" simulationReference="sim1"/>
<repeatedTask id="task2" range="range0" resetModel="true"><listOfRanges><vectorRange id="range0"><value>0</value><value>100</value><value>1000</value><value>50000</value></vectorRange></listOfRanges>
<listOfChanges><setValue modelReference="model" target="/sbml:sbml/sbml:model/sbml:listOfSpecies/sbml:species[@id='IFN']" range="range0"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>range0</ci></math></setValue></listOfChanges>
<listOfSubTasks><subTask order="1" task="task1"/></listOfSubTasks></repeatedTask></listOfTasks></sedML>'''


def test_utf8_bom_is_removed_without_touching_equations_or_other_bytes():
    source = b'<?xml version="1.0"?><sbml><math>x + 1</math></sbml>'
    assert decode_sbml(b'\xef\xbb\xbf' + source).encode() == source
    assert decode_sbml(source).encode() == source


def test_exact_native_sedml_protocol_is_read_without_a_general_task_engine():
    protocol = read_protocol(SEDML)
    assert protocol["ifn_source_coordinates"] == [0, 100, 1000, 50000]
    assert protocol["end_source_time"] == 24
    assert protocol["number_of_steps"] == 1000
    assert protocol["reset_model"]


@pytest.mark.parametrize("invalid", [SEDML.replace('resetModel="true"', 'resetModel="false"'),
                                    SEDML.replace("'IFN'", "'STAT1c'"),
                                    SEDML.replace("<ci>range0</ci>", "<ci>another_range</ci>")])
def test_unrecognized_sedml_changes_stop_instead_of_guessing_protocol(invalid):
    with pytest.raises(ValueError):
        read_protocol(invalid)


def test_full_state_comparison_keeps_small_negative_values_and_checks_near_zero():
    baseline = np.array([[0, 0], [1, 100], [2, 200]], dtype=float)
    tight = baseline.copy()
    tight[0, 1] = -1e-7
    assert compare_states(baseline, tight, ["IFN"])["passed"]
    tight[0, 1] = -0.01
    failure = compare_states(baseline, tight, ["IFN"])
    assert not failure["passed"]
    assert failure["states"][0]["max_abs_difference_source_units"] == 0.01
    tight[1, 0] = 1.1
    with pytest.raises(ValueError):
        compare_states(baseline, tight, ["IFN"])


@pytest.mark.parametrize("steps,end", [(10000000, 24), (1000, 25), (0, 24)])
def test_unbounded_protocol_is_rejected_before_native_engine_or_file_access(steps, end):
    protocol = {"ifn_source_coordinates": [0], "reset_model": True,
                "start_source_time": 0, "end_source_time": end, "number_of_steps": steps}
    with pytest.raises(ValueError):
        simulate_native("/does/not/exist.xml", protocol, 0)


def test_native_roadrunner_adapter_sets_initial_concentration_and_selects_concentration(tmp_path):
    pytest.importorskip("roadrunner")
    # In 2 L, concentration 3 has amount 6: selecting bare IFN would be wrong.
    source = '''<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="fixture">
    <listOfCompartments><compartment id="compartment" size="2" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="IFN" compartment="compartment" initialConcentration="3" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    </model></sbml>'''
    path = tmp_path / "fixture.xml"
    path.write_text(source)
    protocol = {"start_source_time": 0, "end_source_time": 1, "number_of_steps": 2,
                "ifn_source_coordinates": [0, 3], "reset_model": True}
    baseline = simulate_native(path, protocol, 3)
    zero = simulate_native(path, protocol, 0)
    assert np.array_equal(baseline["trajectory"][:, 1], [3, 3, 3])
    assert np.array_equal(zero["trajectory"][:, 1], [0, 0, 0])
