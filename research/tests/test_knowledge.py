"""The source inventory preserves model namespaces and reaction relationships."""

import json
from pathlib import Path
import sqlite3

import pytest

pytest.importorskip("libsbml")

from vhcell.knowledge import import_sbml


TOY_SBML = '''<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
 <model id="toy" timeUnits="second" substanceUnits="mole" extentUnits="mole">
  <listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>
  <listOfSpecies>
   <species id="A" compartment="cell" initialConcentration="2" boundaryCondition="false" hasOnlySubstanceUnits="false" constant="false"/>
   <species id="B" compartment="cell" initialConcentration="0" boundaryCondition="false" hasOnlySubstanceUnits="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="k" value="0.1" constant="true"/></listOfParameters>
  <listOfReactions><reaction id="R" reversible="false" fast="false">
   <listOfReactants><speciesReference species="A" stoichiometry="2" constant="true"/></listOfReactants>
   <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
   <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>A</ci></apply></math></kineticLaw>
  </reaction></listOfReactions>
 </model>
</sbml>'''


def test_import_preserves_stoichiometry_kinetics_and_namespace(tmp_path: Path):
    source = tmp_path / "toy.xml"
    source.write_text(TOY_SBML)
    connection = sqlite3.connect(":memory:")
    for model_id in ("model_one", "model_two"):
        import_sbml(connection, model_id, source, {"context": model_id})
    assert connection.execute("SELECT count(*) FROM components WHERE kind='species'").fetchone()[0] == 4
    participants = connection.execute(
        "SELECT species_id, stoichiometry FROM reaction_participants WHERE model_id=? ORDER BY species_id",
        ("model_one",)).fetchall()
    assert participants == [("A", -2.0), ("B", 1.0)]
    payload = json.loads(connection.execute(
        "SELECT payload FROM components WHERE model_id=? AND kind='reaction' AND local_id='R'",
        ("model_one",)).fetchone()[0])
    assert payload["kinetic_law"] == "k * A"


def test_cached_model_identity_cannot_silently_change(tmp_path: Path):
    source = tmp_path / "toy.xml"
    source.write_text(TOY_SBML)
    connection = sqlite3.connect(":memory:")
    first = import_sbml(connection, "native", source, {"context": "protocol_a"})
    second = import_sbml(connection, "native", source, {"context": "protocol_a"})
    assert first["sha256"] == second["sha256"]
    assert second["already_present"]
    source.write_text(TOY_SBML.replace('initialConcentration="2"', 'initialConcentration="3"'))
    with pytest.raises(ValueError, match="immutable"):
        import_sbml(connection, "native", source, {"context": "protocol_a"})


def test_context_change_requires_a_new_model_record(tmp_path: Path):
    source = tmp_path / "toy.xml"
    source.write_text(TOY_SBML)
    connection = sqlite3.connect(":memory:")
    import_sbml(connection, "native", source, {"context": "protocol_a"})
    with pytest.raises(ValueError, match="immutable"):
        import_sbml(connection, "native", source, {"context": "protocol_b"})


def test_sbml_infinite_bounds_remain_explicit_in_strict_json(tmp_path: Path):
    source = tmp_path / "toy.xml"
    source.write_text(TOY_SBML.replace('id="k" value="0.1"', 'id="k" value="INF"'))
    connection = sqlite3.connect(":memory:")
    import_sbml(connection, "native", source, {"context": "protocol_a"})
    payload = json.loads(connection.execute(
        "SELECT payload FROM components WHERE kind='parameter' AND local_id='k'").fetchone()[0])
    assert payload["value"] == "INF"


def test_repeated_species_references_keep_the_total_stoichiometry(tmp_path: Path):
    source = tmp_path / "toy.xml"
    original = '<speciesReference species="A" stoichiometry="2" constant="true"/>'
    source.write_text(TOY_SBML.replace(original, original + original.replace('"2"', '"3"')))
    connection = sqlite3.connect(":memory:")
    import_sbml(connection, "native", source, {"context": "protocol_a"})
    coefficient = connection.execute(
        "SELECT stoichiometry FROM reaction_participants WHERE species_id='A'").fetchone()[0]
    assert coefficient == -5


def test_level_two_local_parameters_preserve_reaction_scope(tmp_path: Path):
    # SBML Level 2 calls local values Parameter, while Level 3 calls them
    # LocalParameter. Their names can shadow a global parameter legitimately.
    source = tmp_path / "legacy.xml"
    source.write_text('''<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
      <model id="legacy"><listOfUnitDefinitions><unitDefinition id="per_second"><listOfUnits>
        <unit kind="second" exponent="-1"/></listOfUnits></unitDefinition></listOfUnitDefinitions>
      <listOfCompartments><compartment id="cell" size="1"/></listOfCompartments>
      <listOfSpecies><species id="A" compartment="cell" initialConcentration="2"/></listOfSpecies>
      <listOfParameters><parameter id="k" value="0.1"/></listOfParameters>
      <listOfReactions><reaction id="R" reversible="false">
        <listOfReactants><speciesReference species="A"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>A</ci></apply></math>
          <listOfParameters><parameter id="k" value="0.7" units="per_second"/></listOfParameters>
        </kineticLaw></reaction></listOfReactions></model></sbml>''')
    connection = sqlite3.connect(":memory:")
    import_sbml(connection, "legacy", source, {"context": "fixture"})
    payload = json.loads(connection.execute(
        "SELECT payload FROM components WHERE kind='reaction' AND local_id='R'").fetchone()[0])
    assert payload["local_parameters"] == [{"id": "k", "value": 0.7, "units": "per_second"}]
    global_value = json.loads(connection.execute(
        "SELECT payload FROM components WHERE kind='parameter' AND local_id='k'").fetchone()[0])
    assert global_value["value"] == 0.1
