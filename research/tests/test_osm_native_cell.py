from pathlib import Path
import sys

import numpy as np
import roadrunner

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from simulate_mcf10a_osm import driver_expression


def test_exported_sbml_interpolates_measured_signal_in_seconds():
    import libsbml
    document = libsbml.SBMLDocument(3,2)
    model = document.createModel()
    model.setId("test_osm_signal")
    field=model.createParameter()
    field.setId("input_signal")
    field.setValue(0)
    field.setConstant(False)
    law=model.createAssignmentRule()
    law.setVariable("input_signal")
    law.setMath(libsbml.parseL3Formula(driver_expression([0,1,3],[0,.8,.2])))
    cell=roadrunner.RoadRunner(libsbml.writeSBMLToString(document))
    for second,expected in [(0,0),(30,.4),(60,.8),(120,.5),(180,.2),(240,.2)]:
        cell.model.setTime(second)
        assert np.isclose(cell["input_signal"],expected)
