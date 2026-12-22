#!/usr/bin/env python3
"""Audit SPARCED expression quantities without changing any native equation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.signaling import PINNED_ASSETS, SPARCED_BASE, SPARCED_COMMIT

AVOGADRO_SOURCE = 6.023e23
NATIVE_SHA256 = "b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c"
EXTRA_SOURCES = {
    "bin/modules/RunPrep.py": (3272, "f2aca9a767da26156b3bf6ef7992689a3628e44f"),
    "bin/modules/RunSPARCED.py": (3701, "43d66b40bc6edd7b4daa389dfef2811b326187ad"),
    "bin/modules/SGEmodule.py": (4113, "e9472c062205c9f76f0a09bfb35d29a009de8cba"),
    "jupyter_notebooks/initializeModel_10A.ipynb": (37661, "3f636ed62c950f0ea0d222f170e871a9ef906dd0"),
}


def decay_coefficient(rate, extent_volume, actual_species_volume):
    """Convert k*c*V_extent to a local concentration decay coefficient."""
    if (not all(math.isfinite(x) for x in [rate, extent_volume, actual_species_volume]) or
            rate < 0 or extent_volume <= 0 or actual_species_volume <= 0):
        raise ValueError("Require a nonnegative finite rate and positive finite volumes.")
    return rate * extent_volume / actual_species_volume


def translation_coefficients(extent, mrna_concentration, mrna_volume, protein_volume, cytoplasm_volume):
    """Keep local-mRNA, protein-concentration and reference-mRNA bases distinct."""
    if not all(math.isfinite(x) and x > 0 for x in [mrna_concentration, mrna_volume, protein_volume, cytoplasm_volume]):
        raise ValueError("Translation quantity denominators must be finite and positive.")
    return {"per_actual_local_mrna_per_second": extent / (mrna_concentration * mrna_volume),
            "protein_concentration_rate_per_mrna_concentration": extent / (mrna_concentration * protein_volume),
            "per_cytoplasmic_reference_mrna_per_second": extent / (mrna_concentration * cytoplasm_volume)}


def parse_ratelaws(source):
    """Retain builder row-based parameter identities; do not substitute Omics rates."""
    records = []
    for row_number, row in enumerate(csv.reader(source.splitlines(), delimiter="\t")):
        if row_number == 0:
            continue
        if len(row) < 3:
            raise ValueError("Incomplete pinned ratelaw row.")
        values = [float(value) for value in row[3:] if value.strip() and value.strip().lower() != "nan"]
        ids = [f"k{row_number}_{i}" for i in range(1, len(values) + 1)]
        records.append({"id": row[0], "extent_compartment": row[1], "source_formula": row[2],
                        "source_parameter_values": values, "native_parameter_ids": ids,
                        "mrna_names": sorted(set(re.findall(r"\bm_\w+", row[2])))})
    return records


def pinned_source(path, relative, expected, *, download=False):
    size, blob = expected
    if not path.exists() and download:
        with urllib.request.urlopen(SPARCED_BASE + relative, timeout=60) as response:
            content = response.read(size + 1)
    else:
        content = path.read_bytes()
    identity = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if len(content) != size or identity != blob:
        raise ValueError(f"Pinned source mismatch: {relative}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return content.decode(), {"path": str(path.resolve()), "source_path": relative,
        "url": SPARCED_BASE + relative, "bytes": len(content), "git_blob_sha1": identity,
        "sha256": hashlib.sha256(content).hexdigest()}


def ast_names(node):
    names = [node.getName()] if node.isName() else []
    for i in range(node.getNumChildren()):
        names.extend(ast_names(node.getChild(i)))
    return names


def toy_decay_sbml(libsbml, species_volume, extent_volume):
    """An independent one-reaction semantic control, never saved over a model."""
    text = f'''<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
    <model id="expression_unit_control"><listOfCompartments>
    <compartment id="actual" size="{species_volume}" constant="true"/>
    <compartment id="extent_basis" size="{extent_volume}" constant="true"/>
    </listOfCompartments><listOfSpecies><species id="mRNA" compartment="actual" initialConcentration="3"
    hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfParameters><parameter id="k" value="0.02" constant="true"/></listOfParameters>
    <listOfReactions><reaction id="decay" reversible="false"><listOfReactants>
    <speciesReference species="mRNA" stoichiometry="1" constant="true"/></listOfReactants>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>mRNA</ci>
    <ci>extent_basis</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>'''
    if libsbml.readSBMLFromString(text).getModel() is None:
        raise ValueError("Independent semantic control is not valid XML.")
    return text


def main():
    import libsbml
    import numpy as np
    import roadrunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/sparced"))
    parser.add_argument("--output", type=Path, default=Path("results/expression_quantity_audit.json"))
    args = parser.parse_args()
    cache = args.cache.resolve()
    texts, source_records = {}, []
    for relative in ["input_files/OmicsData.txt", "input_files/Compartments.txt", "input_files/Species.txt",
                     "input_files/Ratelaws.txt", "input_files/Initializer.txt", "input_files/GeneReg.txt",
                     "jupyter_notebooks/createModel_o4a.ipynb"]:
        texts[relative], record = pinned_source(cache / relative, relative, PINNED_ASSETS[relative])
        source_records.append(record)
    new_source_bytes = 0
    for relative, expected in EXTRA_SOURCES.items():
        existing = cache / "hybrid_sources" / relative
        target = existing if existing.exists() else cache / "expression_audit_sources" / relative
        texts[relative], record = pinned_source(target, relative, expected, download=True)
        source_records.append(record)
        if "expression_audit_sources" in target.parts:
            new_source_bytes += record["bytes"]
    native_path = cache / "jupyter_notebooks/SPARCEDo4a_v1.xml"
    before_hash = hashlib.sha256(native_path.read_bytes()).hexdigest()
    if before_hash != NATIVE_SHA256:
        raise ValueError("Audit requires the retained native model, not any candidate variant.")
    document = libsbml.readSBMLFromFile(str(native_path)); model = document.getModel()
    omics = list(csv.DictReader(texts["input_files/OmicsData.txt"].splitlines(), delimiter="\t"))
    input_species = {row[0]: row for row in csv.reader(texts["input_files/Species.txt"].splitlines(), delimiter="\t") if row}
    overrides = {row["Step1_mrna"]: float(row["Step1_mrna_mpc"]) for row in
                 csv.DictReader(texts["input_files/Initializer.txt"].splitlines(), delimiter="\t") if row["Step1_mrna"]}
    ratelaws = parse_ratelaws(texts["input_files/Ratelaws.txt"])
    native = roadrunner.RoadRunner(str(native_path))
    species_ids = list(native.model.getFloatingSpeciesIds())
    reaction_ids = list(native.model.getReactionIds())
    original_state = np.asarray(native.model.getFloatingSpeciesConcentrations()).copy()
    volume = {item.getId(): item.getSize() for item in model.getListOfCompartments()}
    vc = volume["Cytoplasm"]
    mpc_to_cytoref_nm = 1e9 / (vc * AVOGADRO_SOURCE)
    controls = []
    for actual_volume, extent_volume in [(2, 2), (6, 6), (6, 2)]:
        toy = roadrunner.RoadRunner(toy_decay_sbml(libsbml, actual_volume, extent_volume))
        observed = -float(toy.model.getFloatingSpeciesConcentrationRates()[0]) / 3
        expected = decay_coefficient(0.02, extent_volume, actual_volume)
        if not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError("Native engine failed the independent extent/concentration control.")
        controls.append({"actual_species_volume": actual_volume, "extent_volume_factor": extent_volume,
                         "observed_per_second_coefficient": observed, "analytic_expected": expected,
                         "is_counterfactual_mismatched_volume_example": actual_volume != extent_volume})
    # Only transient in-memory state probes: source XML, parameters and native
    # initial values on disk remain unchanged. No integration is performed.
    state = original_state.copy()
    for row in omics:
        state[species_ids.index("m_" + row["gene"])] = 1.0
    for law in ratelaws:
        if re.fullmatch(r"vTL\d+", law["id"]) and model.getReaction(law["id"]) is not None:
            for name in ast_names(model.getReaction(law["id"]).getKineticLaw().getMath()):
                if model.getSpecies(name) is not None and not name.startswith("m_"):
                    state[species_ids.index(name)] = 1.0
    state[species_ids.index("EIF4E")] = 100.0
    probes = []
    for mrna_value in [1.0, 2.0]:
        for row in omics:
            state[species_ids.index("m_" + row["gene"])] = mrna_value
        native.model.setTime(0)
        native.model.setFloatingSpeciesConcentrations(state)
        probes.append({"rhs": np.asarray(native.model.getFloatingSpeciesConcentrationRates()).copy(),
                       "extents": np.asarray(native.model.getReactionRates()).copy()})
    decay_records, transcription_records = [], []
    for index, row in enumerate(omics, 1):
        gene, mrna = row["gene"], "m_" + row["gene"]
        species = model.getSpecies(mrna); actual_compartment = species.getCompartment(); vm = volume[actual_compartment]
        if species.getHasOnlySubstanceUnits():
            raise ValueError(f"Unexpected amount-valued mRNA symbol: {mrna}")
        decay = model.getReaction(f"vTCd{index}")
        names = ast_names(decay.getKineticLaw().getMath())
        compartments = [name for name in names if name in volume]
        parameters = [name for name in names if model.getParameter(name) is not None]
        if len(compartments) != 1 or len(parameters) != 1 or names.count(mrna) != 1:
            raise ValueError(f"Unexpected native mRNA decay expression: {decay.getId()}")
        parameter = model.getParameter(parameters[0]); k = parameter.getValue()
        extent = float(probes[0]["extents"][reaction_ids.index(decay.getId())])
        effective = extent / vm  # mRNA concentration probe is exactly 1 nM.
        predicted = decay_coefficient(k, volume[compartments[0]], vm)
        derivative_difference = float(probes[1]["rhs"][species_ids.index(mrna)] - probes[0]["rhs"][species_ids.index(mrna)])
        production = model.getReaction(f"vTC{index}")
        production_extent = float(probes[0]["extents"][reaction_ids.index(production.getId())])
        production_names = ast_names(production.getKineticLaw().getMath())
        production_volumes = [name for name in production_names if name in volume]
        if len(production_volumes) != 1:
            raise ValueError("Transcription extent lacks one explicit source volume factor.")
        production_parameters = [name for name in production_names if model.getParameter(name) is not None]
        leak_ids = [name for name in production_parameters if re.fullmatch(r"k\d+_1", name)]
        max_ids = [name for name in production_parameters if re.fullmatch(r"k\d+_2", name)]
        if len(leak_ids) != 1 or len(max_ids) != 1:
            raise ValueError("Unexpected transcription leak/max parameter layout.")
        leak_value, max_value = [model.getParameter(name).getValue() for name in [leak_ids[0], max_ids[0]]]
        if not (math.isclose(leak_value, float(row["kTCleak"]), rel_tol=1e-6, abs_tol=1e-14) and
                math.isclose(max_value, float(row["kTCmaxs"]), rel_tol=1e-6, abs_tol=1e-14)):
            raise ValueError("Native transcription leak/max parameters differ from pinned Omics.")
        rhs_expected = (production_extent - extent) / vm
        if not (math.isclose(effective, predicted, rel_tol=1e-10, abs_tol=1e-14) and
                math.isclose(derivative_difference, -effective, rel_tol=1e-8, abs_tol=1e-12) and
                math.isclose(float(probes[0]["rhs"][species_ids.index(mrna)]), rhs_expected, rel_tol=1e-9, abs_tol=1e-12)):
            raise ValueError(f"Native reaction extent/direct RHS mismatch for {mrna}")
        reference_rna = overrides.get(gene, float(row["Exp RNA"]))
        initial = species.getInitialConcentration()
        decay_records.append({"gene": gene, "reaction": decay.getId(), "formula": libsbml.formulaToL3String(decay.getKineticLaw().getMath()),
            "omics_compartment": row["comp"], "input_species_compartment_overridden_by_builder": input_species[mrna][1],
            "actual_sbml_mrna_compartment": actual_compartment, "actual_volume_litre": vm,
            "extent_volume_factor": compartments[0], "extent_volume_litre": volume[compartments[0]],
            "parameter": parameter.getId(), "parameter_value": k, "parameter_units": parameter.getUnits(),
            "native_annotation_present": bool(species.getAnnotationString().strip()),
            "omics_kTCd_per_second": float(row["kTCd"]), "effective_native_decay_per_second": effective,
            "native_to_omics_rate_ratio": None if float(row["kTCd"]) == 0 else effective / float(row["kTCd"]),
            "rhs_change_when_mrna_increases_1_to_2": derivative_difference,
            "probe1_extent_rate": extent, "probe1_mrna_concentration_rhs": float(probes[0]["rhs"][species_ids.index(mrna)]),
            "source_rna_reference_copies_after_initializer": reference_rna,
            "initial_concentration_matches_cytoplasmic_reference": math.isclose(initial, reference_rna * mpc_to_cytoref_nm, rel_tol=1e-6, abs_tol=1e-12),
            "initial_local_amount_if_interpreted_as_copies": initial * vm * 1e-9 * AVOGADRO_SOURCE,
            "actual_to_cytoplasmic_reference_volume_ratio": vm / vc})
        transcription_records.append({"gene": gene, "reaction": production.getId(),
            "formula": libsbml.formulaToL3String(production.getKineticLaw().getMath()),
            "extent_volume_factor": production_volumes[0], "actual_mrna_compartment": actual_compartment,
            "extent_to_actual_volume_ratio": volume[production_volumes[0]] / vm,
            "probe1_birth_concentration_per_second": production_extent / vm,
            "probe1_local_birth_copies_per_second_if_literal": production_extent * 1e-9 * AVOGADRO_SOURCE,
            "probe1_cytoplasmic_reference_birth_copies_per_second": production_extent / vm / mpc_to_cytoref_nm,
            "native_leak_parameter": {"id": leak_ids[0], "value": leak_value},
            "native_max_parameter": {"id": max_ids[0], "value": max_value},
            "omics_kTCleak": float(row["kTCleak"]), "omics_kTCmaxs": float(row["kTCmaxs"])})
    translation_records, omitted = [], []
    for law in ratelaws:
        if not re.fullmatch(r"vTL\d+", law["id"]):
            continue
        row = omics[int(law["id"][3:]) - 1]
        reaction = model.getReaction(law["id"])
        if reaction is None:
            omitted.append({"reaction": law["id"], "gene": row["gene"], "reason": "No native reaction; builder skips empty stoichiometry columns."})
            continue
        if len(law["mrna_names"]) != 1 or reaction.getNumProducts() != 1:
            raise ValueError("Unexpected translation substrate/product mapping.")
        parameters = []
        for identifier, source_value in zip(law["native_parameter_ids"], law["source_parameter_values"]):
            parameter = model.getParameter(identifier)
            if parameter is None or parameter.getValue() != float(f"{source_value:.6e}"):
                raise ValueError(f"Final native translation parameter differs from pinned Ratelaws: {identifier}")
            parameters.append({"id": identifier, "value": parameter.getValue(), "source_value": source_value,
                               "runtime_value_at_control": float(native[identifier]),
                               "constant": parameter.getConstant(), "declared_units": parameter.getUnits()})
            if float(native[identifier]) != parameter.getValue():
                raise ValueError(f"Runtime native translation parameter differs from declared value: {identifier}")
        mrna = model.getSpecies(law["mrna_names"][0]); product = model.getSpecies(reaction.getProduct(0).getSpecies())
        extent = float(probes[0]["extents"][reaction_ids.index(law["id"])])
        doubled_extent = float(probes[1]["extents"][reaction_ids.index(law["id"])])
        if not math.isclose(doubled_extent, 2 * extent, rel_tol=1e-10, abs_tol=1e-25):
            raise ValueError("Native translation law is not linear in its mRNA probe.")
        translation_records.append({**law, "gene": row["gene"], "native_formula": libsbml.formulaToL3String(reaction.getKineticLaw().getMath()),
            "actual_mrna_compartment": mrna.getCompartment(), "product": product.getId(),
            "product_compartment": product.getCompartment(), "product_native_annotation_present": bool(product.getAnnotationString().strip()),
            "final_native_parameters_from_Ratelaws": parameters,
            "omics_kTLnatSchwan_s": float(row["kTLnatSchwan_s"]), "omics_kTLnatLit_s": float(row["kTLnatLit_s"]),
            "extent_to_mrna_volume_ratio": volume[law["extent_compartment"]] / volume[mrna.getCompartment()],
            "extent_to_product_volume_ratio": volume[law["extent_compartment"]] / volume[product.getCompartment()],
            "probe1_extent_rate": extent, "probe2_extent_rate": doubled_extent,
            "probe1_quantity_coefficients": translation_coefficients(extent, 1, volume[mrna.getCompartment()], volume[product.getCompartment()], vc)})
    eif4e_controls = []
    for row in omics:
        state[species_ids.index("m_" + row["gene"])] = 1.0
    tp53_product = model.getSpecies(model.getReaction("vTL1").getProduct(0).getSpecies())
    for eif4e in [0.0, 100.0, 200.0]:
        state[species_ids.index("EIF4E")] = eif4e
        native.model.setFloatingSpeciesConcentrations(state)
        extent = float(native.model.getReactionRates()[reaction_ids.index("vTL1")])
        concentration_rate = extent / volume[tp53_product.getCompartment()]
        expected = model.getParameter("k3_1").getValue() * eif4e / (model.getParameter("k3_2").getValue() + eif4e)
        if not math.isclose(concentration_rate, expected, rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError("Native TP53 translation gate differs from its audited source expression.")
        eif4e_controls.append({"EIF4E_nM_probe": eif4e, "m_TP53_nM_probe": 1.0,
                              "observed_product_concentration_rate": concentration_rate,
                              "analytic_from_final_native_parameters": expected})
    unchanged = hashlib.sha256(native_path.read_bytes()).hexdigest() == before_hash
    source_excerpts = {}
    for relative, source in texts.items():
        if relative.endswith(".py"):
            source_excerpts[relative] = [{"line": i, "text": line} for i, line in enumerate(source.splitlines(), 1)
                if any(token in line for token in ["ts = 30", "NSteps =", "kTCd", "vTC =", "vTCd", "xm =", "Nb =", "Nd =", "mpc2nM_Vc", "xmN", "xgac,kTC", "xgac,kTCleak"])]
        elif relative.endswith(".ipynb"):
            notebook = json.loads(source)
            source_excerpts[relative] = [{"cell": cell_i, "line_in_cell": line_i, "text": line}
                for cell_i, cell in enumerate(notebook["cells"]) if cell.get("cell_type") == "code"
                for line_i, line in enumerate("".join(cell["source"]).splitlines(), 1)
                if any(token in line for token in ["sp_input = sp_input.loc", "genesComp", "mRNAnames", "mpc2nmcf_Vc", "kTL_nat", "kTLadjustwhile", "setFixedParameterById", "kTLest = kTLest", "pExp_nM", "VxTL", "mExp_nM", "Step1_mrna", "ParamsAll_10Ai"]) ]
    report = {"upstream_commit": SPARCED_COMMIT, "scope": "Read-only quantity audit; no native/candidate equation or initialization changes, no integration.",
        "native_model_sha256_before": before_hash, "native_model_sha256_after": hashlib.sha256(native_path.read_bytes()).hexdigest(),
        "native_model_unchanged": unchanged, "source_records": source_records, "source_excerpts": source_excerpts,
        "source_Avogadro": AVOGADRO_SOURCE, "volumes_litre": volume,
        "source_model_unit_attributes": {"substance": model.getSubstanceUnits(), "time": model.getTimeUnits(),
                                         "volume": model.getVolumeUnits(), "extent": model.getExtentUnits()},
        "probe_convention": "Transient mRNA concentrations 1 and 2; native parameters unchanged; non-mRNA translation regulators set to 1, EIF4E=100, time=0; numerical controls only.",
        "mrna_entries": len(decay_records), "actual_mrna_compartments": dict(Counter(x["actual_sbml_mrna_compartment"] for x in decay_records)),
        "all_decay_volume_factors_match_actual_mrna_compartment": all(x["extent_volume_factor"] == x["actual_sbml_mrna_compartment"] for x in decay_records),
        "all_decay_coefficients_match_omics_per_second": all(math.isclose(x["effective_native_decay_per_second"], x["omics_kTCd_per_second"], rel_tol=1e-6, abs_tol=1e-14) for x in decay_records),
        "all_mrna_initial_values_match_cytoplasmic_reference": all(x["initial_concentration_matches_cytoplasmic_reference"] for x in decay_records),
        "decay": decay_records, "transcription": transcription_records,
        "native_translation_reactions": len(translation_records), "translation": translation_records, "omitted_translation_slots": omitted,
        "all_native_translation_parameters_match_pinned_Ratelaws": True,
        "native_tp53_translation_gate_controls": eif4e_controls,
        "source_gene_labels_are_not_identity_validation": True,
        "native_mrna_annotation_present_count": sum(x["native_annotation_present"] for x in decay_records),
        "translated_product_annotation_present_count": sum(x["product_native_annotation_present"] for x in translation_records),
        "independent_decay_semantics_controls": controls, "additional_source_bytes": new_source_bytes,
        "integration_limit": "Nuclear mRNA numerical initial values use Cytoplasm-reference conversion while assigned Nucleus. This is a quantity-basis issue, not a 1/3 decay timescale in the retained XML. Final translation values come from pinned Ratelaws; the upstream initializer documents subsequent/alternative calibration and overrides, not replayed here. No direct Omics kTL, RNA/ATP coupling or biological correction is assumed.",
        "solver": "libRoadRunner " + roadrunner.__version__}
    report["passed_numerical_quantity_checks"] = bool(unchanged and report["all_decay_coefficients_match_omics_per_second"] and
        report["all_decay_volume_factors_match_actual_mrna_compartment"] and report["all_mrna_initial_values_match_cytoplasmic_reference"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if len(payload.encode()) + new_source_bytes > 5 * 1024 ** 2:
        raise RuntimeError("Expression audit additional assets exceed the 5 MiB cap.")
    args.output.write_text(payload)
    print(json.dumps({key: report[key] for key in ["passed_numerical_quantity_checks", "mrna_entries", "actual_mrna_compartments",
        "all_decay_coefficients_match_omics_per_second", "native_translation_reactions", "omitted_translation_slots", "native_model_unchanged"]}, indent=2))
    return 0 if report["passed_numerical_quantity_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
