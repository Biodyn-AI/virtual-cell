#!/usr/bin/env python3
"""Check an invertible coordinate change against unchanged native SPARCED."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import libsbml
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.expression_amounts import (AVOGADRO_SI, AVOGADRO_SOURCE, AmountRHS,
                                      coordinates_from_sbml)
from vhcell.signaling import LIGANDS, PINNED_ASSETS, SPARCED_COMMIT, inspect_sbml_units
from vhcell.signaling_sparse import (BoundedSparseJacobian, ConcentrationRHS,
                                     integrate_sparse)

NATIVE_SHA256 = "b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned_text(cache, relative):
    content = (cache / relative).read_bytes()
    size, expected = PINNED_ASSETS[relative]
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if len(content) != size or blob != expected:
        raise ValueError(f"Pinned source mismatch: {relative}")
    return content.decode(), {"path": relative, "bytes": size, "git_blob_sha1": blob,
                              "sha256": hashlib.sha256(content).hexdigest()}


def difference(left, right, names, times, atol, rtol):
    """Report every column, with declared tolerance independent of observed error."""
    if left.shape != right.shape or left.shape != (len(times), len(names)):
        raise ValueError("Comparison arrays must have the full matching sample and state order.")
    absolute = np.abs(left - right)
    normalized = absolute / (atol + rtol * np.maximum(np.abs(left), np.abs(right)))
    row, column = np.unravel_index(np.argmax(normalized), normalized.shape)
    finite = bool(np.all(np.isfinite(left)) and np.all(np.isfinite(right)))
    return {"passed": finite and bool(np.max(normalized) <= 1), "all_finite": finite,
            "sample_count": len(times), "column_count": len(names),
            "absolute_tolerance": atol, "relative_tolerance": rtol,
            "maximum_absolute_difference": float(np.max(absolute)),
            "maximum_normalized_difference": float(normalized[row, column]),
            "worst_column": names[column], "worst_time_s": float(times[row]),
            "per_column": {name: {"max_abs": float(np.max(absolute[:, index])),
                                   "max_normalized": float(np.max(normalized[:, index]))}
                           for index, name in enumerate(names)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/sparced"))
    parser.add_argument("--reference", type=Path,
                        default=Path("runs/signaling_baseline/egf_1nM_tight.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/expression_amount_normalization.json"))
    parser.add_argument("--trace", type=Path, default=Path("runs/expression_amounts/egf_1nM_amount_coordinates.npz"))
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    footprint = sum(path.stat().st_size for path in project.rglob("*") if path.is_file())
    if footprint >= 1024**3 or shutil.disk_usage(project).free < 1024**3:
        raise RuntimeError("Project/free-disk guard failed before bounded execution.")
    model_path = args.cache / "jupyter_notebooks/SPARCEDo4a_v1.xml"
    if sha256(model_path) != NATIVE_SHA256:
        raise ValueError("Native source model changed.")
    sources, texts = [], {}
    for relative in ("input_files/OmicsData.txt", "input_files/Observables.txt",
                     "input_files/Species.txt", "input_files/Initializer.txt",
                     "input_files/Ratelaws.txt", "jupyter_notebooks/createModel_o4a.ipynb"):
        texts[relative], receipt = pinned_text(args.cache, relative)
        sources.append(receipt)
    omics = list(csv.DictReader(texts["input_files/OmicsData.txt"].splitlines(), delimiter="\t"))
    mrna_ids = {"m_" + row["gene"] for row in omics}
    sbml = model_path.read_text()
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    units = inspect_sbml_units(model_path)
    if not units["concentrations_are_nM"]:
        raise ValueError("The source concentration/volume unit contract is unverified.")
    native = ConcentrationRHS(sbml, {name: float(name == "E") for name in LIGANDS})
    coordinates = coordinates_from_sbml(sbml, native.species, native.initial_state, mrna_ids)
    adapter = AmountRHS(native, coordinates)
    indices = {name: index for index, name in enumerate(native.species)}
    reaction_ids = list(native.roadrunner.model.getReactionIds())
    reference_file = np.load(args.reference)
    columns = reference_file["columns"].tolist()
    reference = reference_file["trajectory"]
    if columns != ["time_s", *native.species] or reference.shape != (121, 1197):
        raise ValueError("The retained complete one-hour native reference is required.")
    times, concentrations = reference[:, 0], reference[:, 1:]
    if not np.array_equal(times, np.linspace(0, 3600, 121)):
        raise ValueError("Unexpected retained reference protocol/grid.")
    np.testing.assert_allclose(concentrations[0], native.initial_state, atol=0, rtol=0)
    encoded = coordinates.encode(concentrations)
    decoded = coordinates.decode(encoded)
    round_trip = difference(concentrations, decoded, list(native.species), times, 1e-25, 1e-14)
    source_fluxes, mapped_fluxes = [], []
    conjugacy_residual = 0.0
    for t, c, q in zip(times, concentrations, encoded):
        native(t, c)
        source_fluxes.append(native.roadrunner.model.getReactionRates().copy())
        mapped_fluxes.append(adapter.native_reaction_extents(t, q))
        # Compare at exactly the decoded vector, so cancellation in the stiff
        # promoter RHS is not mistaken for a coordinate-map inconsistency.
        derivative = adapter(t, q)
        expected = coordinates.encode(native(t, coordinates.decode(q)))
        conjugacy_residual = max(conjugacy_residual, float(np.max(np.abs(derivative - expected))))
    extent_replay = difference(np.asarray(source_fluxes), np.asarray(mapped_fluxes),
                               reaction_ids, times, 1e-25, 1e-12)

    # Reproduce the source builder's volume-adjusted observable projection.
    species_rows = list(csv.DictReader(texts["input_files/Species.txt"].splitlines(), delimiter="\t"))
    source_compartments = {row["species"]: row["compartment"] for row in species_rows}
    observable_rows = list(csv.reader(texts["input_files/Observables.txt"].splitlines(), delimiter="\t"))
    observable_names = observable_rows[0][1:]
    projection = np.zeros((len(native.species), len(observable_names)))
    observable_species = []
    for row in observable_rows[1:]:
        name = row[0]
        if name in mrna_ids:
            continue
        if name not in indices or source_compartments[name] != model.getSpecies(name).getCompartment():
            raise ValueError("Source observable species/compartment differs from native model.")
        weights = np.asarray(row[1:], dtype=float)
        if weights.shape != (len(observable_names),) or np.any(weights < 0):
            raise ValueError("Unexpected source observable coefficient row.")
        volume_ratio = coordinates.volumes[source_compartments[name]] / coordinates.volumes["Cytoplasm"]
        projection[indices[name]] = weights * volume_ratio
        observable_species.append(name)
    if len(observable_species) != 773 or len(observable_names) != 102:
        raise ValueError("Unexpected source observable coverage.")
    exact_observables = difference(concentrations @ projection, decoded @ projection,
                                   observable_names, times, 1e-20, 1e-14)
    print("Pinned source/replay checks complete; integrating unchanged ODE in new coordinates.", flush=True)
    native_run = integrate_sparse(native, times, 1e-9, 1e-12, jacobian_mode="fixed")
    if not native_run["success"]:
        raise RuntimeError("Fresh native comparison solve failed: " + native_run["message"])
    jacobian = BoundedSparseJacobian(native)
    started = time.monotonic()
    solution = solve_ivp(adapter, (0, 3600), adapter.initial_state.copy(), method="BDF", t_eval=times,
                         rtol=1e-9, atol=coordinates.scaled_atol(1e-12), vectorized=False,
                         jac=lambda t, q: coordinates.push_jacobian(jacobian(t, coordinates.decode(q))))
    solve_metadata = {"success": bool(solution.success), "message": solution.message,
                      "wall_seconds": time.monotonic() - started, "nfev": solution.nfev,
                      "njev": solution.njev, "nlu": solution.nlu, "relative_tolerance": 1e-9,
                      "native_nM_absolute_tolerance": 1e-12,
                      "coordinate_atol": "D * 1e-12 nM; D is each metadata row's scale_from_native_nM",
                      "jacobian": "D * J_concentration * D^-1; native fixed finite-difference perturbations",
                      "negative_concentrations_clipped": False}
    if not solution.success or len(solution.t) != len(times):
        raise RuntimeError("Amount-coordinate solve failed: " + solution.message)
    amount_concentrations = coordinates.decode(solution.y.T)
    native_concentrations = native_run.pop("trajectory")[:, 1:]
    native_run.pop("columns")
    integrated_native = difference(native_concentrations, amount_concentrations,
                                   list(native.species), times, 1e-7, 1e-4)
    integrated_reference = difference(concentrations, amount_concentrations,
                                      list(native.species), times, 1e-6, .005)
    integrated_observables = difference(native_concentrations @ projection,
                                        amount_concentrations @ projection,
                                        observable_names, times, 1e-7, 1e-4)
    native_solved_fluxes, amount_solved_fluxes = [], []
    for t, c, q in zip(times, native_concentrations, solution.y.T):
        native(t, c)
        native_solved_fluxes.append(native.roadrunner.model.getReactionRates().copy())
        amount_solved_fluxes.append(adapter.native_reaction_extents(t, q))
    integrated_extents = difference(np.asarray(native_solved_fluxes), np.asarray(amount_solved_fluxes),
                                    reaction_ids, times, 1e-25, 1e-4)

    pten_index = indices["PTEN"]
    pten_rna_index = indices["m_PTEN"]
    pten_source = next(row for row in omics if row["gene"] == "PTEN")
    native(0, native.initial_state)
    rates = dict(zip(reaction_ids, native.roadrunner.model.getReactionRates().tolist()))
    volume = coordinates.volumes["Cytoplasm"]
    pten_observable = projection[:, observable_names.index("PTEN")]
    if {native.species[i]: float(pten_observable[i]) for i in np.flatnonzero(pten_observable)} != {"PTEN": 1., "PIP3_PTEN": 1.}:
        raise ValueError("PTEN source observable unexpectedly differs from the two-state pool.")
    pten_reaction_ids = ["vTL102", "vTC102", "vTCd102", "vTLCd85", "vPd64", "vP105", "vP106", "vP107"]
    pten_reactions = {}
    for name in pten_reaction_ids:
        reaction = model.getReaction(name)
        pten_reactions[name] = {"formula": libsbml.formulaToL3String(reaction.getKineticLaw().getMath()),
            "reactants": {p.getSpecies(): p.getStoichiometry() for p in reaction.getListOfReactants()},
            "products": {p.getSpecies(): p.getStoichiometry() for p in reaction.getListOfProducts()},
            "initial_native_extent": rates[name], "initial_mol_per_s": rates[name] * 1e-9}
    derivative = native(0, native.initial_state)
    pool_extent = rates["vTL102"] - rates["vTLCd85"] - rates["vPd64"]
    pool_rhs_extent = float(derivative @ pten_observable) * volume
    # The native RHS sums free/complex binding terms before the pool projection.
    # Those large terms cancel algebraically but leave floating-point error.
    # Bound that error from ALL contributing terms, including each internally
    # canceling term, rather than judging it relative to the tiny net flux.
    pool_terms = []
    pool_net_reactions = {}
    for reaction in model.getListOfReactions():
        count, net = 0., 0.
        for sign, participants in [(-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())]:
            for participant in participants:
                if participant.getSpecies() in {"PTEN", "PIP3_PTEN"}:
                    count += participant.getStoichiometry()
                    net += sign * participant.getStoichiometry()
        if count:
            pool_terms.append(count * abs(rates[reaction.getId()]))
        if net:
            pool_net_reactions[reaction.getId()] = net
    if pool_net_reactions != {"vTL102": 1., "vTLCd85": -1., "vPd64": -1.}:
        raise ValueError("Unexpected PTEN pool reaction closure.")
    roundoff_bound = 64 * np.finfo(float).eps * sum(pool_terms)
    pool_residual = abs(pool_extent - pool_rhs_extent)
    pten_pool_balance_passed = bool(pool_residual <= roundoff_bound)
    initializer_rows = list(csv.DictReader(texts["input_files/Initializer.txt"].splitlines(), delimiter="\t"))
    initializer_pten_mentions = [{"row": index + 2, "column": key} for index, row in enumerate(initializer_rows)
                                  for key, value in row.items() if value == "PTEN"]
    pten = {"source_omics": pten_source, "final_parameters": {
                name: {"value": model.getParameter(name).getValue(), "declared_units": model.getParameter(name).getUnits()}
                for name in ["k104_1", "k104_2", "k2963", "k228", "k2414"]},
            "cytoplasm_litre": volume, "mRNA_native_nM": float(native.initial_state[pten_rna_index]),
            "mRNA_reference_mol": float(adapter.initial_state[pten_rna_index]),
            "mRNA_source_copy_equivalent": float(adapter.initial_state[pten_rna_index] * AVOGADRO_SOURCE),
            "mRNA_SI_molecule_equivalent": float(adapter.initial_state[pten_rna_index] * AVOGADRO_SI),
            "free_protein_native_nM": float(native.initial_state[pten_index]),
            "free_protein_mol": float(adapter.initial_state[pten_index]),
            "free_protein_source_copy_equivalent": float(adapter.initial_state[pten_index] * AVOGADRO_SOURCE),
            "total_observable_native_nM": float(native.initial_state @ pten_observable),
            "total_observable_mol": float(native.initial_state @ pten_observable * volume * 1e-9),
            "translation_reaction_only_adds_PTEN_and_does_not_consume_RNA_or_energy":
                pten_reactions["vTL102"]["products"] == {"PTEN": 1.} and not pten_reactions["vTL102"]["reactants"],
            "gross_synthesis_native_nmol_per_s": rates["vTL102"],
            "gross_synthesis_mol_chain_per_s": rates["vTL102"] * 1e-9,
            "gross_synthesis_SI_chain_equivalent_per_s": rates["vTL102"] * 1e-9 * AVOGADRO_SI,
            "gross_synthesis_mmol_chain_per_h": rates["vTL102"] * 1e-6 * 3600,
            "specific_demand_conversion": "native_nmol_chain_per_s * 1e-6 * 3600 / dry_mass_g = mmol_chain/gDW/h",
            "dry_mass_selected_by_this_audit": None,
            "total_pool_balance_passed": pten_pool_balance_passed,
            "total_pool_source_stoichiometric_closure": pool_net_reactions,
            "total_pool_roundoff_bound_native_extent": roundoff_bound,
            "total_pool_roundoff_bound_definition": "64 * machine_epsilon * sum(abs(rate) * total PTEN-pool participation stoichiometry), including internally canceling binding terms",
            "total_pool_absolute_residual_native_extent": pool_residual,
            "initializer_exact_PTEN_mentions": initializer_pten_mentions,
            "gross_minus_degradation_native_extent": pool_extent,
            "direct_total_pool_rhs_times_volume": pool_rhs_extent, "reactions": pten_reactions,
            "physical_scope": "PTEN and m_PTEN share the native cytoplasmic compartment. This source-compatible amount boundary does not validate isoform, molecular availability, translation calibration or resource stoichiometry."}
    source_unchanged = sha256(model_path) == NATIVE_SHA256
    gates = {"source_unchanged": source_unchanged, "coordinate_round_trip": round_trip["passed"],
             "all_native_reaction_extents": extent_replay["passed"],
             "exact_conjugacy": conjugacy_residual == 0, "source_observable_round_trip": exact_observables["passed"],
             "amount_vs_fresh_native_all_states": integrated_native["passed"],
             "amount_vs_retained_CVODE_all_states": integrated_reference["passed"],
             "amount_vs_native_all_solved_extents": integrated_extents["passed"],
             "amount_vs_native_all_source_observables": integrated_observables["passed"],
             "PTEN_pool_balance": pten_pool_balance_passed}
    report = {"claim": "An invertible coordinate reparameterization preserving native fitted equations; no physical correction or new biological validation.",
              "source_commit": SPARCED_COMMIT, "native_model_sha256": NATIVE_SHA256,
              "reference_sha256": sha256(args.reference), "sources": sources,
              "execution_source_sha256": {str(p.relative_to(project)): sha256(p) for p in
                  [Path(__file__), project / "src/vhcell/expression_amounts.py", project / "src/vhcell/signaling_sparse.py"]},
              "environment": {p: importlib.metadata.version(p) for p in ["numpy", "scipy", "libroadrunner", "python-libsbml"]},
              "initial_disk_guard": {"project_bytes": footprint, "free_bytes": shutil.disk_usage(project).free},
              "units": units,
              "protocol": {"duration_s": 3600, "samples": 121, "initial_E_nM": 1., "other_native_ligands_nM": 0.,
                           "source_native_initials_otherwise_unchanged": True},
              "coordinate_kinds": dict(Counter(row["quantity_kind"] for row in coordinates.metadata)),
              "coordinates": coordinates.metadata, "state_round_trip": round_trip,
              "reaction_extent_replay": extent_replay, "maximum_conjugacy_residual": conjugacy_residual,
              "source_observable_round_trip": exact_observables,
              "amount_solver": solve_metadata, "fresh_native_solver": native_run,
              "amount_vs_fresh_native_all_states": integrated_native,
              "amount_vs_retained_CVODE_all_states": integrated_reference,
              "amount_vs_fresh_native_reaction_extents": integrated_extents,
              "amount_vs_fresh_native_source_observables": integrated_observables,
              "PTEN": pten, "gates": gates, "passed": all(gates.values()),
              "limitations": ["22 nuclear RNA coordinates remain cytoplasmic-reference amounts, not local physical molecule counts.",
                  "280 nonzero promoter states are effective conserved-pool fractions; CDKN2A's two zero-pool states retain native coordinates, not DNA copy counts.",
                  "Legacy source Avogadro differs from exact SI; neither is inserted into continuous equations.",
                  "Source extent unit is unset and individual parameter units are incomplete. PTEN-specific nmol-chain/s interpretation uses source concentration, volume and second conventions; there is no whole-model dimensional-consistency claim.",
                  "Numerical equivalence does not establish mechanistic identifiability, physical transcript compartments, isoform or metabolic coupling."]}
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.trace, time_s=times, coordinates=solution.y.T,
                        concentrations_nM=amount_concentrations, species=np.asarray(native.species))
    report["trace"] = {"path": str(args.trace), "bytes": args.trace.stat().st_size, "sha256": sha256(args.trace)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "gates": gates, "PTEN_gross_chain_per_s": pten["gross_synthesis_SI_chain_equivalent_per_s"],
                      "output": str(args.output)}, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
