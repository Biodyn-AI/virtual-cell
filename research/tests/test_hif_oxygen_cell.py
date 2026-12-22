from pathlib import Path
import sys

import libsbml
import numpy as np
import roadrunner

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from simulate_hif_oxygen_cell import oxygen_factor


def test_oxygen_factor_turns_on_at_exposure_and_switches_at_three_hours():
    document=libsbml.SBMLDocument(3,2)
    model=document.createModel()
    model.setId("test_oxygen")
    for name in ("hypoxic","stock"):
        p=model.createParameter()
        p.setId(name)
        p.setValue(0.)
        p.setConstant(name=="hypoxic")
    rule=model.createAssignmentRule()
    rule.setVariable("stock")
    rule.setMath(libsbml.parseL3Formula(oxygen_factor("hypoxic",[-.5,2.])))
    cell=roadrunner.RoadRunner(libsbml.writeSBMLToString(document))
    for signal,second,target in ((0,1,1),(1,0,.5),(1,10799,.5),(1,10800,3.)):
        cell["hypoxic"]=signal
        cell.model.setTime(second)
        assert np.isclose(cell["stock"],target)
