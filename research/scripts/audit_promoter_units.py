#!/usr/bin/env python3
"""Audit upstream promoter quantity conventions without editing model equations."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import urllib.request

from vhcell.promoter_units import concentration_rhs
from vhcell.signaling import PINNED_ASSETS, SPARCED_BASE, SPARCED_COMMIT


HYBRID_SOURCES = {
    "bin/modules/RunPrep.py": (3272, "f2aca9a767da26156b3bf6ef7992689a3628e44f"),
    "bin/modules/RunSPARCED.py": (3701, "43d66b40bc6edd7b4daa389dfef2811b326187ad"),
    "bin/modules/SGEmodule.py": (4113, "e9472c062205c9f76f0a09bfb35d29a009de8cba"),
}


def pinned_bytes(path, relative, expected, download=False):
    """Verify authoritative Git-tree identity, including any preexisting cache."""
    size, blob = expected
    if not path.exists() and download:
        with urllib.request.urlopen(SPARCED_BASE + relative, timeout=60) as response:
            content = response.read(size + 1)
    else:
        if path.stat().st_size != size:
            raise ValueError(f"Pinned source size mismatch: {relative}")
        content = path.read_bytes()
    actual = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
    if len(content) != size or actual != blob:
        raise ValueError(f"Pinned source identity mismatch: {relative}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return content, {"path": str(path), "url": SPARCED_BASE + relative,
                     "bytes": len(content), "git_blob_sha1": blob,
                     "sha256": hashlib.sha256(content).hexdigest()}


def toy_sbml(libsbml, volume, multiply_volume):
    """Two-state control with explicitly per-second parameters; never saved over native XML."""
    document = libsbml.SBMLDocument(3, 2)
    model = document.createModel()
    model.setId("promoter_unit_control")
    model.setSubstanceUnits("nanomole")
    model.setVolumeUnits("litre")
    model.setTimeUnits("second")
    for identifier, kind, scale, exponent in [("nanomole", libsbml.UNIT_KIND_MOLE, -9, 1),
                                               ("per_second", libsbml.UNIT_KIND_SECOND, 0, -1)]:
        definition = model.createUnitDefinition(); definition.setId(identifier)
        unit = definition.createUnit(); unit.setKind(kind); unit.setScale(scale)
        unit.setExponent(exponent); unit.setMultiplier(1)
    compartment = model.createCompartment(); compartment.setId("cell")
    compartment.setSize(volume); compartment.setUnits("litre")
    compartment.setSpatialDimensions(3); compartment.setConstant(True)
    for identifier, value in [("A", 0.3), ("I", 0.7)]:
        species = model.createSpecies(); species.setId(identifier); species.setCompartment("cell")
        species.setInitialConcentration(value); species.setHasOnlySubstanceUnits(False)
        species.setBoundaryCondition(False); species.setConstant(False)
    for identifier, value in [("kon", 0.1), ("koff", 0.2)]:
        parameter = model.createParameter(); parameter.setId(identifier); parameter.setValue(value)
        parameter.setConstant(True); parameter.setUnits("per_second")
    for identifier, substrate, product, parameter in [("on", "I", "A", "kon"), ("off", "A", "I", "koff")]:
        reaction = model.createReaction(); reaction.setId(identifier); reaction.setReversible(False)
        reactant = reaction.createReactant(); reactant.setSpecies(substrate)
        reactant.setStoichiometry(1); reactant.setConstant(True)
        result = reaction.createProduct(); result.setSpecies(product)
        result.setStoichiometry(1); result.setConstant(True)
        formula = f"{parameter} * {substrate}" + (" * cell" if multiply_volume else "")
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula(formula))
    return libsbml.writeSBMLToString(document)


def main():
    import libsbml
    import numpy as np
    import roadrunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/sparced"))
    parser.add_argument("--output", type=Path, default=Path("runs/signaling_baseline/unit_audit.json"))
    args = parser.parse_args()
    cache = args.cache.resolve()
    source_records = []
    source_text = {}
    for relative, expected in HYBRID_SOURCES.items():
        content, record = pinned_bytes(cache / "hybrid_sources" / relative, relative, expected, True)
        source_records.append(record); source_text[relative] = content.decode()
    for relative in ["input_files/OmicsData.txt", "input_files/Compartments.txt",
                     "jupyter_notebooks/createModel_o4a.ipynb"]:
        content, record = pinned_bytes(cache / relative, relative, PINNED_ASSETS[relative])
        source_records.append(record); source_text[relative] = content.decode()
    model_path = cache / "jupyter_notebooks/SPARCEDo4a_v1.xml"
    original_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if original_hash != "b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c":
        raise ValueError("Audit requires the retained native baseline model, not an untracked variant")
    document = libsbml.readSBMLFromFile(str(model_path)); model = document.getModel()
    with (cache / "input_files/OmicsData.txt").open(newline="") as handle:
        omics = list(csv.DictReader(handle, delimiter="\t"))
    cytoplasm = model.getCompartment("Cytoplasm").getSize()
    switches = []
    for index, row in enumerate(omics, 1):
        gene = row["gene"]; active = model.getSpecies("ag_" + gene); inactive = model.getSpecies("ig_" + gene)
        if active is None or inactive is None or active.getCompartment() != inactive.getCompartment():
            raise ValueError(f"Unrecognized promoter species: {gene}")
        if active.getHasOnlySubstanceUnits() or inactive.getHasOnlySubstanceUnits():
            raise ValueError(f"Promoter is not a concentration-valued symbol: {gene}")
        compartment = model.getCompartment(active.getCompartment()); volume = compartment.getSize()
        laws = {}
        for prefix, source_column, substrate in [("vGac", "kGac", inactive.getId()), ("vGin", "kGin", active.getId())]:
            reaction = model.getReaction(prefix + str(index)); math_node = reaction.getKineticLaw().getMath()
            names = [math_node.getChild(i).getName() for i in range(math_node.getNumChildren())]
            parameters = [name for name in names if model.getParameter(name) is not None]
            if math_node.getType() != libsbml.AST_TIMES or len(names) != 2 or substrate not in names or len(parameters) != 1:
                raise ValueError(f"Unexpected switching law: {reaction.getId()}")
            parameter = model.getParameter(parameters[0]); source_value = float(row[source_column])
            if not math.isclose(parameter.getValue(), source_value, rel_tol=1e-6, abs_tol=1e-15):
                raise ValueError(f"Parameter differs from source convention: {reaction.getId()}")
            laws[prefix] = {"id": reaction.getId(), "formula": libsbml.formulaToL3String(math_node),
                            "parameter": parameter.getId(), "value": parameter.getValue(),
                            "declared_parameter_units": parameter.getUnits(), "source_column": source_column}
        total = active.getInitialConcentration() + inactive.getInitialConcentration()
        source_copies = float(row["Exp GCN"])
        reference = source_copies * 1e9 / (cytoplasm * 6.023e23)
        rate = laws["vGac"]["value"] + laws["vGin"]["value"]
        switches.append({"gene": gene, "compartment": compartment.getId(), "volume_litre": volume,
                         "amount_only": active.getHasOnlySubstanceUnits() or inactive.getHasOnlySubstanceUnits(),
                         "laws": laws, "source_nominal_copy_number": source_copies,
                         "initial_total_concentration_nM": total,
                         "source_cytoplasmic_reference_concentration_nM": reference,
                         "initial_matches_cytoplasmic_conversion": math.isclose(total, reference, rel_tol=1e-6, abs_tol=1e-12),
                         "implied_local_amount_copies_using_source_Avogadro": total * volume * 1e-9 * 6.023e23,
                         "original_per_second_rate_sum": rate,
                         "native_relaxation_rate_if_k_is_per_second": rate / volume,
                         "numerical_rate_ratio": 1 / volume})
    if len(switches) != 141:
        raise ValueError("Unexpected number of upstream promoter entries")
    print("Checking tiny concentration/extent controls", flush=True)
    controls = []
    for volume in [2.0, 5.0]:
        for multiply_volume in [False, True]:
            control = roadrunner.RoadRunner(toy_sbml(libsbml, volume, multiply_volume))
            names = list(control.model.getFloatingSpeciesIds())
            derivative = float(control.model.getFloatingSpeciesConcentrationRates()[names.index("A")])
            expected = concentration_rhs(0.3, 0.7, 0.1, 0.2, volume, multiply_volume)
            if not math.isclose(derivative, expected, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Backend did not follow the tested concentration/extent relation")
            controls.append({"volume_litre": volume, "multiply_extent_by_volume": multiply_volume,
                             "observed_d_active_nM_per_second": derivative, "analytic_expected": expected})
    print("Evaluating native TP53 promoter RHS only; no integration", flush=True)
    native = roadrunner.RoadRunner(str(model_path)); names = list(native.model.getFloatingSpeciesIds())
    baseline = np.asarray(native.model.getFloatingSpeciesConcentrations()).copy()
    active_index = names.index("ag_TP53"); inactive_index = names.index("ig_TP53")
    total = float(baseline[active_index] + baseline[inactive_index])
    promoter = next(record for record in switches if record["gene"] == "TP53")
    activation = promoter["laws"]["vGac"]["value"]; inactivation = promoter["laws"]["vGin"]["value"]
    native_controls = []
    for fraction in [0.0, 0.5, 1.0]:
        concentrations = baseline.copy(); concentrations[active_index] = total * fraction
        concentrations[inactive_index] = total * (1 - fraction)
        native.model.setTime(0); native.model.setFloatingSpeciesConcentrations(concentrations)
        rates = np.asarray(native.model.getFloatingSpeciesConcentrationRates())
        expected = concentration_rhs(total * fraction, total * (1 - fraction), activation, inactivation,
                                     promoter["volume_litre"], False)
        original = activation * total * (1 - fraction) - inactivation * total * fraction
        if not math.isclose(float(rates[active_index]), expected, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("Native TP53 derivative differs from audited SBML extent law")
        native_controls.append({"active_fraction": fraction,
                                "observed_active_derivative_nM_per_second": float(rates[active_index]),
                                "observed_inactive_derivative_nM_per_second": float(rates[inactive_index]),
                                "extent_semantics_expected": expected,
                                "hybrid_per_second_convention_expected": original})
    unchanged = hashlib.sha256(model_path.read_bytes()).hexdigest() == original_hash
    builder_notebook = json.loads(source_text["jupyter_notebooks/createModel_o4a.ipynb"])
    builder_excerpt = [line for cell in builder_notebook["cells"] if cell["cell_type"] == "code"
                       for line in "".join(cell["source"]).splitlines()
                       if any(token in line for token in ["genesComp", "mpc2nMVc", "genesIC", "xgac_mpc_D", "xgin_mpc_D"])]
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "upstream_commit": SPARCED_COMMIT,
              "scope": "Source convention audit, not a claim that all prior biological predictions are wrong",
              "native_model_sha256": original_hash, "original_model_file_unchanged": unchanged,
              "source_model_unit_attributes": {"substance": model.getSubstanceUnits(),
                                                "time": model.getTimeUnits(), "volume": model.getVolumeUnits(),
                                                "extent": model.getExtentUnits()},
              "source_records": source_records,
              "source_excerpts": {relative: [{"line": number, "text": line} for number, line in enumerate(text.splitlines(), 1)
                                           if any(token in line for token in ["poisson.pmf", "ts = 30", "NSteps =", "xgac_mpc_D", "xgin_mpc_D", "gExp_mpc =", "if flagD", "xgacN = genedata", "xginN = genedata"])]
                                  for relative, text in source_text.items() if relative.endswith(".py")},
              "builder_quantity_excerpts": builder_excerpt,
              "promoter_entries": len(switches), "switching_reactions": len(switches) * 2,
              "compartment_counts": dict(Counter(record["compartment"] for record in switches)),
              "all_initial_totals_match_cytoplasmic_conversion": all(record["initial_matches_cytoplasmic_conversion"] for record in switches),
              "all_source_parameters_match": True, "all_switch_laws_lack_volume_multiplier": True,
              "parameter_units_declared": any(law["declared_parameter_units"] for record in switches for law in record["laws"].values()),
              "switches": switches,
              "toy_controls": controls, "native_tp53_rhs_controls": native_controls,
              "solver": "libRoadRunner " + roadrunner.__version__,
              "normative_references": ["https://pmc.ncbi.nlm.nih.gov/articles/PMC5451324/",
                                       "https://sbml.org/libsbml/class_reaction.html"],
              "proposed_separate_variant": "Multiply each promoter-switch kinetic law by its species compartment volume; retain k values. Do not apply before quantity-basis review and a separately versioned test contract.",
              "unresolved_quantity_basis": "Builder uses cytoplasmic-reference conversion even for promoter states assigned to other compartments; do not equate these directly with physical local gene copy counts.",
              "source_convention_mismatch_detected": any(not math.isclose(record["observed_active_derivative_nM_per_second"], record["hybrid_per_second_convention_expected"], rel_tol=1e-6, abs_tol=1e-12) for record in native_controls),
              "correction_applied": False, "passed_numerical_semantics_controls": unchanged}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "promoter_entries": len(switches),
                      "compartments": report["compartment_counts"], "tp53": promoter,
                      "native_controls": native_controls, "toy_controls": controls,
                      "unchanged": unchanged}, indent=2), flush=True)


if __name__ == "__main__":
    main()
