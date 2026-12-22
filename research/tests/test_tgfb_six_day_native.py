from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simulate_tgfb_six_day_native import weighted_production


def test_native_gain_scales_the_limiting_log_response_and_preserves_positive_birth():
    assert weighted_production(-.75,.5) == pytest.approx(-.5)
    assert weighted_production(3.,.5) == pytest.approx(1.)
    assert weighted_production(-.95,0.) == 0.
    assert weighted_production(-.95,1.) == pytest.approx(-.95)
    with pytest.raises(ValueError):
        weighted_production(-1.,.5)


def test_day_six_counts_use_the_deposited_second_replicate_spelling_once():
    from score_tgfb_six_day_native import day_six_columns
    physical = ["TGFB_KO_Day0_Replicate_1","TGFB_KO_Day0_Replicate_2",
                "TGFB_KO_Day6_Replicate_1","TGFB_KO_Day6_Replicated_2"]
    assert day_six_columns(physical) == [0,1,2,3]
    with pytest.raises(ValueError):
        day_six_columns(physical[:-1])


def test_native_emt_driver_multiplies_only_myc_birth_at_every_knot_and_after_day_five():
    from simulate_tgfb_six_day_native import add_emt_myc, EMT_DRIVER
    import libsbml
    import numpy as np
    import roadrunner
    xml = """<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model timeUnits="second" substanceUnits="mole" extentUnits="mole"><listOfCompartments><compartment id="c" constant="true" size="1"/></listOfCompartments><listOfSpecies><species id="m_MYC" compartment="c" initialConcentration="1" constant="false" boundaryCondition="false" hasOnlySubstanceUnits="false"/></listOfSpecies><listOfReactions><reaction id="birth" reversible="false"><listOfProducts><speciesReference species="m_MYC" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>3</cn></math></kineticLaw></reaction></listOfReactions></model></sbml>"""
    states=[.5,1.,1.5,2.,2.5]
    adapted=add_emt_myc(xml,"birth",-.5,states)
    cell=roadrunner.RoadRunner(adapted)
    assert cell[EMT_DRIVER] == 0.
    for day in [0,.5,1,2,3,4,5,6,8]:
        cell.model.setTime(day*86400.)
        cell[EMT_DRIVER]=0.
        assert cell.model.getReactionRates()[0] == pytest.approx(3.)
        cell[EMT_DRIVER]=1.
        expected=3*2**(-.5*np.interp(day,range(6),[0.,*states]))
        assert cell.model.getReactionRates()[0] == pytest.approx(expected)
    assert libsbml.readSBMLFromString(adapted).getModel().getNumRules() == 0
