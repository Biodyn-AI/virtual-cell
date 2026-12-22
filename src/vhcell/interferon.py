"""Execute native Kok2020 Huh7.5 SBML without reinterpreting source units.

The BioModels curator supplies discrete ligand coordinates. These are retained
separately from experimental pM labels because the exported nM annotations do
not give a consistent physical dose conversion.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def decode_sbml(content: bytes) -> str:
    """Remove only an optional UTF-8 BOM rejected by RoadRunner's XML loader."""
    return content.decode("utf-8-sig")


def read_protocol(source: str) -> dict:
    """Read the specific supplied reset-and-dose SED-ML protocol, not an engine."""
    root = ET.fromstring(source)
    ns = {"s": "http://sed-ml.org/sed-ml/level1/version4",
          "m": "http://www.w3.org/1998/Math/MathML"}
    models = root.findall("s:listOfModels/s:model", ns)
    courses = root.findall("s:listOfSimulations/s:uniformTimeCourse", ns)
    tasks = root.findall("s:listOfTasks/s:task", ns)
    repeats = root.findall("s:listOfTasks/s:repeatedTask", ns)
    if not all(len(items) == 1 for items in [models, courses, tasks, repeats]):
        raise ValueError("Expected one native model, time course, task and dose repetition.")
    model, course, task, repeat = models[0], courses[0], tasks[0], repeats[0]
    ranges = repeat.findall("s:listOfRanges/s:vectorRange", ns)
    changes = repeat.findall("s:listOfChanges/s:setValue", ns)
    subtasks = repeat.findall("s:listOfSubTasks/s:subTask", ns)
    if (len(ranges) != 1 or len(changes) != 1 or len(subtasks) != 1 or
            repeat.get("resetModel") != "true" or task.get("modelReference") != model.get("id") or
            task.get("simulationReference") != course.get("id") or subtasks[0].get("task") != task.get("id")):
        raise ValueError("Unsupported native repeated-task structure.")
    vector, change = ranges[0], changes[0]
    target = "/sbml:sbml/sbml:model/sbml:listOfSpecies/sbml:species[@id='IFN']"
    math = change.find("m:math", ns)
    if (change.get("target") != target or change.get("modelReference") != model.get("id") or
            repeat.get("range") != vector.get("id") or change.get("range") != vector.get("id") or
            math is None or len(math) != 1 or math[0].tag != f"{{{ns['m']}}}ci" or
            math[0].text.strip() != vector.get("id") or len(model) != 0):
        raise ValueError("Only the unchanged native direct IFN coordinate range is supported.")
    start, initial, end = [float(course.get(name)) for name in ["outputStartTime", "initialTime", "outputEndTime"]]
    steps = int(course.get("numberOfSteps"))
    coordinates = [float(item.text) for item in vector.findall("s:value", ns)]
    if (not np.all(np.isfinite([start, initial, end] + coordinates)) or start != 0 or initial != 0 or
            not 0 < end <= 24 or not 1 <= steps <= 1000 or not coordinates or min(coordinates) < 0):
        raise ValueError("Native protocol exceeds bounded source time/dose recording limits.")
    algorithm = course.find("s:algorithm", ns)
    return {"model_source": model.get("source"), "start_source_time": start,
            "end_source_time": end, "number_of_steps": steps, "reset_model": True,
            "ifn_source_coordinates": coordinates,
            "source_algorithm": None if algorithm is None else algorithm.attrib,
            "source_algorithm_parameters": [] if algorithm is None else
            [item.attrib for item in algorithm.findall("s:listOfAlgorithmParameters/s:algorithmParameter", ns)]}


def audit_sbml(path: Path) -> dict:
    """Preserve declared SBML units and every consistency diagnostic."""
    import libsbml
    document = libsbml.readSBMLFromFile(str(path))
    model = document.getModel()
    if model is None or document.getNumErrors(libsbml.LIBSBML_SEV_ERROR):
        raise ValueError("Native SBML could not be parsed without errors.")
    document.checkConsistency()
    issues = [{"severity": document.getError(i).getSeverityAsString(),
               "category": document.getError(i).getCategoryAsString(),
               "message": document.getError(i).getMessage()} for i in range(document.getNumErrors())]
    if any(item["severity"] in {"Error", "Fatal"} for item in issues):
        raise ValueError("Native SBML has unresolved consistency errors.")
    unit_definitions = {definition.getId(): [{"kind": libsbml.UnitKind_toString(unit.getKind()),
        "exponent": unit.getExponent(), "scale": unit.getScale(), "multiplier": unit.getMultiplier()}
        for unit in definition.getListOfUnits()] for definition in model.getListOfUnitDefinitions()}
    if unit_definitions.get("time") != [{"kind": "second", "exponent": 1, "scale": 0, "multiplier": 3600}]:
        raise ValueError("Native source must explicitly use hours; no inferred time conversion.")
    species = [{"id": item.getId(), "name": item.getName(), "compartment": item.getCompartment(),
                "initial_concentration": item.getInitialConcentration(),
                "substance_units_attribute": item.getSubstanceUnits(),
                "has_only_substance_units": item.getHasOnlySubstanceUnits(),
                "boundary": item.getBoundaryCondition()} for item in model.getListOfSpecies()]
    return {"model_id": model.getId(), "sbml_level": document.getLevel(), "sbml_version": document.getVersion(),
            "species_count": model.getNumSpecies(), "reaction_count": model.getNumReactions(),
            "rules_count": model.getNumRules(), "events_count": model.getNumEvents(),
            "initial_assignments_count": model.getNumInitialAssignments(), "unit_definitions": unit_definitions,
            "compartments": [{"id": item.getId(), "size": item.getSize(), "units_attribute": item.getUnits(),
                              "spatial_dimensions": item.getSpatialDimensions()} for item in model.getListOfCompartments()],
            "species": species, "diagnostics": issues,
            "rules": [{"target": rule.getVariable(), "formula": libsbml.formulaToL3String(rule.getMath())}
                      for rule in model.getListOfRules()]}


def simulate_native(path: Path, protocol: dict, ifn_coordinate: float, *, tighter=False) -> dict:
    """Run exactly one reset native source condition using libRoadRunner CVODE."""
    if (ifn_coordinate not in protocol["ifn_source_coordinates"] or not protocol["reset_model"] or
            not np.isfinite(ifn_coordinate) or not 0 <= ifn_coordinate <= 50000 or
            protocol["start_source_time"] != 0 or not 0 < protocol["end_source_time"] <= 24 or
            not isinstance(protocol["number_of_steps"], int) or not 1 <= protocol["number_of_steps"] <= 1000):
        raise ValueError("Only bounded native reset-and-dose coordinates and recording grids are supported.")
    import roadrunner
    native = roadrunner.RoadRunner(decode_sbml(Path(path).read_bytes()))
    identifiers = list(native.model.getFloatingSpeciesIds())
    if "IFN" not in identifiers or len(identifiers) > 100:
        raise ValueError("Unsupported native model state inventory.")
    # Every condition gets a fresh native instance. With no initial assignments
    # in this pinned source, changing [IFN] at time zero applies only that native
    # SED-ML concentration initialization; it introduces no dosing kinetics.
    native["[IFN]"] = float(ifn_coordinate)
    initial = np.asarray(native.model.getFloatingSpeciesConcentrations()).copy()
    native.setIntegrator("cvode")
    native.integrator.stiff = True
    native.integrator.relative_tolerance = 1e-8 if tighter else 1e-6
    native.integrator.absolute_tolerance = 1e-11 if tighter else 1e-9
    native.integrator.maximum_num_steps = 100000
    trajectory = np.asarray(native.simulate(protocol["start_source_time"], protocol["end_source_time"],
        protocol["number_of_steps"] + 1, selections=["time"] + [f"[{name}]" for name in identifiers]))
    if trajectory.shape != (protocol["number_of_steps"] + 1, len(identifiers) + 1) or not np.all(np.isfinite(trajectory)):
        raise FloatingPointError("Native CVODE returned an incomplete or nonfinite trajectory.")
    if not np.array_equal(trajectory[0, 1:], initial):
        raise ValueError("Native trajectory does not begin at the declared initialized state.")
    return {"species_ids": identifiers, "initial": initial, "trajectory": trajectory,
            "settings": {"engine": "libRoadRunner CVODE", "stiff": True,
                "relative_tolerance": native.integrator.relative_tolerance,
                "absolute_tolerance": native.integrator.absolute_tolerance, "maximum_num_steps": 100000}}


def compare_states(primary, tighter, species_ids, *, atol=1e-5, rtol=1e-4) -> dict:
    """Compare every state/sample in native concentration coordinates, no clipping."""
    primary, tighter = np.asarray(primary), np.asarray(tighter)
    if (primary.ndim != 2 or primary.shape != tighter.shape or primary.shape[1] != len(species_ids) + 1 or
            not np.array_equal(primary[:, 0], tighter[:, 0]) or not np.all(np.isfinite(primary)) or
            not np.all(np.isfinite(tighter)) or atol <= 0 or rtol <= 0):
        raise ValueError("State comparison requires complete finite states on the same exact time grid.")
    differences = np.abs(primary[:, 1:] - tighter[:, 1:])
    ratios = differences / (atol + rtol * np.maximum(np.abs(primary[:, 1:]), np.abs(tighter[:, 1:])))
    states = [{"id": name, "max_abs_difference_source_units": float(np.max(differences[:, i])),
               "max_error_to_tolerance_ratio": float(np.max(ratios[:, i])),
               "worst_sample_index": int(np.argmax(ratios[:, i])),
               "primary_min_source_units": float(np.min(primary[:, i + 1])),
               "primary_max_source_units": float(np.max(primary[:, i + 1])),
               "passed": bool(np.all(ratios[:, i] <= 1))} for i, name in enumerate(species_ids)]
    return {"absolute_tolerance_source_units": atol, "relative_tolerance": rtol,
            "criterion": "abs(primary-tighter) <= atol + rtol*max(abs(primary),abs(tighter)); no clipping",
            "state_count": len(species_ids), "samples_per_state": len(primary), "states": states,
            "passed": all(item["passed"] for item in states)}
