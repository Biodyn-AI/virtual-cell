"""Source-preserving inventory of imported SBML mechanisms and relationships.

Model namespaces stay separate. This database is an evidence/source inventory,
not a claim that the models have compatible states or form one simulation.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sqlite3


INVENTORY_FORMAT_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
 model_id TEXT PRIMARY KEY, source_path TEXT NOT NULL,
 sha256 TEXT NOT NULL, metadata TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS components (
 model_id TEXT NOT NULL, kind TEXT NOT NULL, local_id TEXT NOT NULL,
 payload TEXT NOT NULL, PRIMARY KEY (model_id, kind, local_id));
CREATE TABLE IF NOT EXISTS reaction_participants (
 model_id TEXT NOT NULL, reaction_id TEXT NOT NULL, species_id TEXT NOT NULL,
 role TEXT NOT NULL, stoichiometry REAL NOT NULL,
 PRIMARY KEY (model_id, reaction_id, species_id, role));
CREATE INDEX IF NOT EXISTS participant_species
 ON reaction_participants(model_id, species_id);
"""


def import_sbml(connection: sqlite3.Connection, model_id: str, source: Path,
                metadata: dict) -> dict:
    """Import one immutable model record, without joining entities across models.

    The original SBML remains authoritative. Store mathematical definitions and
    annotations, rather than replacing missing kinetics with invented rates.
    Reusing a model ID with changed source or context is an explicit error.
    """
    import libsbml

    if not model_id.strip():
        raise ValueError("An explicit model identifier is required.")
    source = source.resolve()
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    sha256 = digest.hexdigest()
    # Payload format is part of cache identity. Earlier inventories omitted
    # Level-2 reaction-local parameters and must be rebuilt in a fresh database.
    metadata_json = json.dumps({**metadata, "inventory_format_version": INVENTORY_FORMAT_VERSION},
                               sort_keys=True, allow_nan=False)
    connection.executescript(SCHEMA)
    existing = connection.execute("SELECT sha256, metadata FROM models WHERE model_id=?",
                                  (model_id,)).fetchone()
    if existing:
        if existing != (sha256, metadata_json):
            raise ValueError(f"Model ID {model_id!r} is immutable; use a new version/context ID.")
        counts = dict(connection.execute(
            "SELECT kind, count(*) FROM components WHERE model_id=? GROUP BY kind", (model_id,)).fetchall())
        return {"model_id": model_id, "sha256": sha256, "already_present": True, "components": counts}
    document = libsbml.readSBMLFromFile(str(source))
    model = document.getModel()
    if model is None:
        raise ValueError(f"SBML has no readable model: {source}")

    def formula(math_node):
        return libsbml.formulaToL3String(math_node) if math_node is not None else None

    def number(value):
        # Infinite FBC bounds are valid SBML. Preserve their explicit meaning
        # without emitting nonstandard JSON NaN/Infinity or replacing them by zero.
        if math.isfinite(value):
            return value
        return "NaN" if math.isnan(value) else ("INF" if value > 0 else "-INF")

    def component(kind, identifier, element, **fields):
        payload = {"name": element.getName(), "annotation_xml": element.getAnnotationString(),
                   "notes_xml": element.getNotesString(), "sbo_term": element.getSBOTermID(), **fields}
        connection.execute("INSERT INTO components VALUES (?, ?, ?, ?)",
                           (model_id, kind, identifier, json.dumps(payload, allow_nan=False)))

    with connection:
        connection.execute("INSERT INTO models VALUES (?, ?, ?, ?)",
                           (model_id, str(source), sha256, metadata_json))
        component("model", model.getId() or "model", model,
                  sbml_level=document.getLevel(), sbml_version=document.getVersion(),
                  time_units=model.getTimeUnits(), substance_units=model.getSubstanceUnits(),
                  volume_units=model.getVolumeUnits(), extent_units=model.getExtentUnits(),
                  parser_diagnostics=[document.getError(i).getMessage()
                                      for i in range(document.getNumErrors())])
        for compartment in model.getListOfCompartments():
            component("compartment", compartment.getId(), compartment,
                      size=number(compartment.getSize()) if compartment.isSetSize() else None,
                      units=compartment.getUnits(), constant=compartment.getConstant())
        for species in model.getListOfSpecies():
            component("species", species.getId(), species, compartment=species.getCompartment(),
                      substance_units=species.getSubstanceUnits(), boundary=species.getBoundaryCondition(),
                      constant=species.getConstant(), amount_only=species.getHasOnlySubstanceUnits(),
                      initial_amount=number(species.getInitialAmount()) if species.isSetInitialAmount() else None,
                      initial_concentration=(number(species.getInitialConcentration())
                                             if species.isSetInitialConcentration() else None))
        for parameter in model.getListOfParameters():
            component("parameter", parameter.getId(), parameter,
                      value=number(parameter.getValue()) if parameter.isSetValue() else None,
                      units=parameter.getUnits(), constant=parameter.getConstant())
        fbc = model.getPlugin("fbc")
        if fbc is not None:
            for gene in fbc.getListOfGeneProducts():
                component("gene", gene.getId(), gene, label=gene.getLabel())
            for objective in fbc.getListOfObjectives():
                component("objective", objective.getId(), objective, type=objective.getType(),
                          active=objective.getId() == fbc.getActiveObjectiveId(),
                          terms=[{"reaction": term.getReaction(), "coefficient": number(term.getCoefficient())}
                                 for term in objective.getListOfFluxObjectives()])
        for reaction in model.getListOfReactions():
            kinetic_law = reaction.getKineticLaw()
            reaction_fbc = reaction.getPlugin("fbc")
            association = reaction_fbc.getGeneProductAssociation() if reaction_fbc is not None else None
            component("reaction", reaction.getId(), reaction, reversible=reaction.getReversible(),
                      kinetic_law=formula(kinetic_law.getMath()) if kinetic_law else None,
                      local_parameters=([{"id": p.getId(), "value": number(p.getValue()), "units": p.getUnits()}
                                         for p in (kinetic_law.getListOfLocalParameters() if document.getLevel() >= 3
                                                   else kinetic_law.getListOfParameters())] if kinetic_law else []),
                      lower_bound_parameter=reaction_fbc.getLowerFluxBound() if reaction_fbc else None,
                      upper_bound_parameter=reaction_fbc.getUpperFluxBound() if reaction_fbc else None,
                      gene_association_xml=association.toSBML() if association is not None else None)
            for role, participants, sign in (("reactant", reaction.getListOfReactants(), -1),
                                              ("product", reaction.getListOfProducts(), 1),
                                              ("modifier", reaction.getListOfModifiers(), 0)):
                for participant in participants:
                    coefficient = sign * participant.getStoichiometry() if sign else 0
                    # SBML can list the same species more than once on one side.
                    # Preserve its total coefficient instead of dropping a term.
                    connection.execute("""INSERT INTO reaction_participants VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(model_id, reaction_id, species_id, role)
                        DO UPDATE SET stoichiometry=stoichiometry+excluded.stoichiometry""",
                                       (model_id, reaction.getId(), participant.getSpecies(), role, coefficient))
        for index, rule in enumerate(model.getListOfRules()):
            component("rule", f"rule_{index}", rule, variable=rule.getVariable(),
                      type=rule.getElementName(), formula=formula(rule.getMath()))
        for index, assignment in enumerate(model.getListOfInitialAssignments()):
            component("initial_assignment", f"initial_{index}", assignment,
                      symbol=assignment.getSymbol(), formula=formula(assignment.getMath()))
        for function in model.getListOfFunctionDefinitions():
            component("function", function.getId(), function, formula=formula(function.getMath()))
        for index, event in enumerate(model.getListOfEvents()):
            component("event", event.getId() or f"event_{index}", event,
                      trigger=formula(event.getTrigger().getMath()) if event.getTrigger() else None,
                      assignments=[{"variable": a.getVariable(), "formula": formula(a.getMath())}
                                   for a in event.getListOfEventAssignments()])
    counts = dict(connection.execute("SELECT kind, count(*) FROM components WHERE model_id=? GROUP BY kind",
                                     (model_id,)).fetchall())
    return {"model_id": model_id, "sha256": sha256, "already_present": False, "components": counts}
