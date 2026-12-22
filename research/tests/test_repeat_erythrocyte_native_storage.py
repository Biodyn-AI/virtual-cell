import xml.etree.ElementTree as ET

import numpy as np
import pytest
from repeat_erythrocyte_native_storage import match_clock, reservoir_xml


def test_native_clock_uses_only_two_chemical_draws_and_preserves_out_of_grid_clock():
    times = np.array([0.0, 1.0, 2.0, 3.0])
    points = np.array([[8.0, 0.0], [7.0, 2.0], [6.0, 4.0], [5.0, 6.0]])
    assert match_clock(times, points, np.array([6.5, 3.0]), "joint") == pytest.approx(
        1.5
    )
    assert match_clock(times, points, np.array([5.0, 1.0]), "glucose") == pytest.approx(
        3.0
    )
    assert match_clock(times, points, np.array([5.0, 1.0]), "lactate") == pytest.approx(
        0.5
    )


def test_native_adapter_only_changes_compartment_membership_and_boundary_flags():
    base = b'<sbml xmlns="urn:sbml"><model><listOfCompartments><compartment id="c" size="1"/></listOfCompartments><listOfSpecies><species id="G" compartment="c" boundaryCondition="true" constant="true"/><species id="L" compartment="c" boundaryCondition="true" constant="true"/><species id="ATP" compartment="c"/></listOfSpecies><listOfReactions><reaction id="q"/></listOfReactions></model></sbml>'
    root = ET.fromstring(reservoir_xml(base, "G", "L"))
    species = {e.get("id"): e for e in root.findall(".//{*}species")}
    assert (
        species["G"].get("compartment")
        == species["L"].get("compartment")
        == "storage_medium"
    )
    assert species["ATP"].get("compartment") == "c"
    assert species["L"].get("boundaryCondition") == "false"
    assert root.find(".//{*}reaction").get("id") == "q"
