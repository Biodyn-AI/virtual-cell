#!/usr/bin/env python3
"""Nonstationary exact-promoter projections; no physiological validation claim."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

from vhcell.promoter_variant import NATIVE_SHA256

CANDIDATE_SHA256 = "2f0526df650e90fc58950e87759f4287ec16a171cf793980ca50ee308ad685df"
GENES = ("TP53", "BAX", "MYC")


def fresh_output_directory(path):
    """Refuse even an empty existing directory; prior evidence is never replaced."""
    path = Path(path).resolve()
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ValueError("Output directory must be fresh; choose a new --output path") from error
    return path


def relaxation_clock(activation, inactivation, volume, mode):
    if mode not in {"native", "candidate"} or any(not math.isfinite(value) or value <= 0 for value in [activation, inactivation, volume]):
        raise ValueError("Require positive nondegenerate rates, volume and a known mode")
    return (activation + inactivation) / (volume if mode == "native" else 1)


def analytic_all_off(total, activation, inactivation, relaxation, times):
    """Stable exact all-off solution on the model's effective concentration basis."""
    if min(total, activation, inactivation, relaxation) <= 0 or any(t < 0 for t in times):
        raise ValueError("Require a positive pool/rates and nonnegative times")
    equilibrium = total * activation / (activation + inactivation)
    values = []
    for seconds in times:
        active = equilibrium * -math.expm1(-relaxation * seconds)
        values.append((active, total - active))
    return values


def _product_names(node):
    name = node.tag.rsplit("}", 1)[-1]
    if name == "ci":
        return [(node.text or "").strip()]
    if name == "apply" and len(node) >= 3 and node[0].tag.rsplit("}", 1)[-1] == "times":
        return [identifier for child in node[1:] for identifier in _product_names(child)]
    raise ValueError("Unsupported promoter kinetic expression")


def inspect_closed_pair(sbml, gene, mode):
    """Prove the selected promoter equations form an autonomous linear subsystem."""
    model = ET.fromstring(sbml).find("{*}model")
    if model is None or any(model.find("{*}" + name) is not None for name in
                            ["listOfRules", "listOfEvents", "listOfInitialAssignments", "listOfFunctionDefinitions"]):
        raise ValueError("Unsupported hidden model dependencies")
    if model.get("conversionFactor"):
        raise ValueError("Unsupported conversion factor")
    species = {entry.get("id"): entry for entry in model.findall("{*}listOfSpecies/{*}species")}
    active, inactive = "ag_" + gene, "ig_" + gene
    if active not in species or inactive not in species:
        raise ValueError("Missing promoter switch states")
    compartment = species[active].get("compartment")
    if compartment != species[inactive].get("compartment"):
        raise ValueError("Promoter states occupy different compartments")
    for identifier in [active, inactive]:
        entry = species[identifier]
        if any(entry.get(attribute) != "false" for attribute in ["constant", "boundaryCondition", "hasOnlySubstanceUnits"]) or entry.get("conversionFactor"):
            raise ValueError("Unsupported promoter species convention")
    compartments = {entry.get("id"): entry for entry in model.findall("{*}listOfCompartments/{*}compartment")}
    if compartment not in compartments or compartments[compartment].get("constant") != "true":
        raise ValueError("Missing or variable promoter compartment")
    volume = float(compartments[compartment].get("size", "nan"))
    parameters = {entry.get("id"): entry for entry in model.findall("{*}listOfParameters/{*}parameter")}
    found = {}
    for reaction in model.findall("{*}listOfReactions/{*}reaction"):
        net = {active: 0.0, inactive: 0.0}
        for sign, role in [(-1, "Reactants"), (1, "Products")]:
            for reference in reaction.findall(f"{{*}}listOf{role}/{{*}}speciesReference"):
                if reference.get("species") in net:
                    if reference.get("constant") != "true" or len(reference):
                        raise ValueError("Unsupported promoter stoichiometry")
                    net[reference.get("species")] += sign * float(reference.get("stoichiometry", "1"))
        if not any(net.values()):
            continue
        identifier = reaction.get("id", "")
        prefix = "vGac" if identifier.startswith("vGac") else "vGin" if identifier.startswith("vGin") else None
        if prefix is None or prefix in found:
            raise ValueError("Promoter subsystem is not closed to exactly two switch reactions")
        substrate, product = (inactive, active) if prefix == "vGac" else (active, inactive)
        if net != {substrate: -1, product: 1}:
            raise ValueError("Unexpected promoter switch stoichiometry")
        if len(reaction.findall("{*}listOfReactants/{*}speciesReference")) != 1 or len(reaction.findall("{*}listOfProducts/{*}speciesReference")) != 1:
            raise ValueError("Promoter projection has extra reaction participants")
        law = reaction.find("{*}kineticLaw/{*}math")
        names = _product_names(law[0]) if law is not None and len(law) == 1 else []
        rate_ids = [name for name in names if name in parameters]
        if len(rate_ids) != 1:
            raise ValueError("Unsupported promoter kinetic parameters")
        expected = [rate_ids[0], substrate] + ([compartment] if mode == "candidate" else [])
        if Counter(names) != Counter(expected):
            raise ValueError("Promoter kinetic expression has unexpected regulators or volume convention")
        parameter = parameters[rate_ids[0]]
        if parameter.get("constant") != "true":
            raise ValueError("Promoter switching parameter is variable")
        found[prefix] = {"reaction": identifier, "parameter": rate_ids[0],
                         "value": float(parameter.get("value", "nan")), "units": parameter.get("units", "")}
    if set(found) != {"vGac", "vGin"}:
        raise ValueError("Missing promoter switch pair")
    activation, inactivation = found["vGac"]["value"], found["vGin"]["value"]
    relaxation = relaxation_clock(activation, inactivation, volume, mode)
    total = sum(float(species[name].get("initialConcentration", "nan")) for name in [active, inactive])
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid native promoter total")
    return {"gene": gene, "mode": mode, "species": [active, inactive], "compartment": compartment,
            "volume_litre": volume, "activation": activation, "inactivation": inactivation,
            "reaction_ids": [found[prefix]["reaction"] for prefix in ["vGac", "vGin"]],
            "parameter_ids": [found[prefix]["parameter"] for prefix in ["vGac", "vGin"]],
            "declared_parameter_units": [found[prefix]["units"] for prefix in ["vGac", "vGin"]],
            "native_total_concentration": total, "relaxation_per_second": relaxation,
            "time_constant_seconds": 1 / relaxation, "closed_promoter_subsystem_verified": True}


def isolate_promoter(sbml, pair, identifier):
    """Copy exact closed-subsystem math; only initialize its preserved total all-off."""
    import libsbml
    source_document = libsbml.readSBMLFromString(sbml)
    source = source_document.getModel()
    # Clone the complete document before selecting the subsystem. Component-only
    # cloning can lose namespace bindings used by retained RDF annotations.
    document = source_document.clone()
    model = document.getModel(); model.setId(identifier)
    for kind, keep in [("Compartment", {pair["compartment"]}), ("Species", set(pair["species"])),
                       ("Parameter", set(pair["parameter_ids"])), ("Reaction", set(pair["reaction_ids"]))]:
        entries = list(getattr(model, "getListOf" + ("Species" if kind == "Species" else kind + "s"))())
        for entry in entries:
            if entry.getId() not in keep:
                getattr(model, "remove" + kind)(entry.getId())
    for index, name in enumerate(pair["species"]):
        species = model.getSpecies(name)
        species.setInitialConcentration(0 if index == 0 else pair["native_total_concentration"])
    for name in pair["reaction_ids"]:
        if libsbml.writeMathMLToString(model.getReaction(name).getKineticLaw().getMath()) != libsbml.writeMathMLToString(source.getReaction(name).getKineticLaw().getMath()):
            raise ValueError("Projection changed source reaction mathematics")
    projected = libsbml.writeSBMLToString(document)
    checked = inspect_closed_pair(projected, pair["gene"], pair["mode"])
    if not math.isclose(checked["native_total_concentration"], pair["native_total_concentration"], rel_tol=1e-14):
        raise ValueError("Projection changed the preserved promoter total")
    checked["native_total_concentration"] = pair["native_total_concentration"]
    if checked != pair:
        raise ValueError("Projection changed audited pair constants, compartments or initialization total")
    return projected


def simulate_isolated(sbml, times, species, total):
    import numpy as np
    import roadrunner
    model = roadrunner.RoadRunner(sbml)
    model.integrator.relative_tolerance = 1e-10
    model.integrator.absolute_tolerance = total * 1e-12
    model.integrator.maximum_num_steps = 100000
    return np.asarray(model.simulate(times=list(times), selections=["time"] + [f"[{name}]" for name in species]))


def main():
    import numpy as np
    import roadrunner
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path("data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml"))
    parser.add_argument("--candidate", type=Path, default=Path("runs/promoter_variant/promoter_per_second_candidate_v1.xml"))
    parser.add_argument("--output", type=Path, default=Path("runs/promoter_transient"))
    args = parser.parse_args()
    args.output = fresh_output_directory(args.output)
    if shutil.disk_usage(args.output).free < 1_100_000_000:
        raise ValueError("Preserve at least 1 GB free disk plus artifact buffer")
    started = time.monotonic()
    paths = {"native": args.native, "candidate": args.candidate}
    hashes = {"native": NATIVE_SHA256, "candidate": CANDIDATE_SHA256}
    texts = {}
    for mode, path in paths.items():
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != hashes[mode]:
            raise ValueError(f"Pinned {mode} artifact identity mismatch")
        texts[mode] = content.decode()
    pairs = {mode: {gene: inspect_closed_pair(text, gene, mode) for gene in GENES} for mode, text in texts.items()}
    results = {gene: {} for gene in GENES}
    for mode, text in texts.items():
        print(f"Checking full-model {mode} RHS only; no full-model integration", flush=True)
        full = roadrunner.RoadRunner(text)
        names = list(full.model.getFloatingSpeciesIds())
        baseline = np.asarray(full.model.getFloatingSpeciesConcentrations()).copy()
        for gene in GENES:
            pair = pairs[mode][gene]
            total = pair["native_total_concentration"]
            if total != pairs["native"][gene]["native_total_concentration"]:
                raise ValueError("Candidate and native total pools differ")
            active, inactive = [names.index(name) for name in pair["species"]]
            probe = baseline.copy(); probe[active] = 0; probe[inactive] = total
            full.model.setTime(0); full.model.setFloatingSpeciesConcentrations(probe)
            rates = np.asarray(full.model.getFloatingSpeciesConcentrationRates())
            expected_rhs = pair["activation"] * total / (pair["volume_litre"] if mode == "native" else 1)
            if not math.isclose(float(rates[active]), expected_rhs, rel_tol=1e-10, abs_tol=1e-15) or not math.isclose(float(rates[inactive]), -expected_rhs, rel_tol=1e-10, abs_tol=1e-15):
                raise ValueError("Full-model RHS disagrees with the proven closed-subsystem equation")
            isolated = isolate_promoter(text, pair, f"{mode}_{gene}_all_off_diagnostic")
            (args.output / f"{mode}_{gene}.xml").write_text(isolated)
            fast_tau, slow_tau = pairs["native"][gene]["time_constant_seconds"], pairs["candidate"][gene]["time_constant_seconds"]
            times = sorted({0.0, 60.0, 3600.0, *[factor * tau for tau in [fast_tau, slow_tau] for factor in [0.01, 0.1, 1, 3, 10]]})
            observed = simulate_isolated(isolated, times, pair["species"], total)
            analytic = np.asarray(analytic_all_off(total, pair["activation"], pair["inactivation"], pair["relaxation_per_second"], times))
            error = float(np.max(np.abs(observed[:, 1:] - analytic)) / total)
            drift = float(np.max(np.abs(observed[:, 1] + observed[:, 2] - total)))
            if not np.all(np.isfinite(observed)) or np.min(observed[:, 1:]) < -total * 1e-10 or error > 1e-7 or drift > total * 1e-9:
                raise ValueError("Isolated backend trajectory failed analytic or conserved-pool checks")
            data = np.column_stack((observed, analytic))
            trajectory_path = args.output / f"{mode}_{gene}.csv"
            np.savetxt(trajectory_path, data, delimiter=",", header="time_s,observed_active_nM,observed_inactive_nM,analytic_active_nM,analytic_inactive_nM", comments="")
            equilibrium = total * pair["activation"] / (pair["activation"] + pair["inactivation"])
            progress = {f"at_{clock}_time_constant": float(analytic_all_off(total, pair["activation"], pair["inactivation"], pair["relaxation_per_second"], [tau])[0][0] / equilibrium)
                        for clock, tau in [("native", fast_tau), ("candidate", slow_tau)]}
            results[gene][mode] = {**pair, "initial_state": {pair["species"][0]: 0, pair["species"][1]: total},
                                  "full_model_initial_active_rhs_nM_per_second": float(rates[active]), "analytic_initial_rhs": expected_rhs,
                                  "maximum_analytic_error_fraction_of_total": error, "maximum_pool_drift_nM": drift,
                                  "sampled_all_finite_nonnegative": True, "progress_toward_equilibrium": progress,
                                  "isolated_xml_sha256": hashlib.sha256(isolated.encode()).hexdigest(),
                                  "trajectory_csv_sha256": hashlib.sha256(trajectory_path.read_bytes()).hexdigest()}
        del full
    unchanged = all(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[mode] for mode, path in paths.items())
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "controlled_numerical_source_convention_diagnostic_not_physiological_validation",
              "source_model_hashes": hashes, "source_files_unchanged": unchanged, "results": results,
              "protocol": "Each pair separately all-off at its preserved native effective concentration total; other full-model states unchanged for RHS probes; only proven closed two-state projections integrated",
              "expression_quantity_scope": "Actual generated SBML compartments; no physical copy-number inference, no mRNA decay-timescale claim, no rescaling of cytoplasmic-reference initial pools",
              "analytic_domain": "Exact selected autonomous two-state promoter equations only, not the full signaling-cell trajectory",
              "solver": "libRoadRunner " + roadrunner.__version__ + " CVODE on two-state projections",
              "wall_seconds": time.monotonic() - started, "numerical_controls_passed": unchanged}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if sum(path.stat().st_size for path in args.output.iterdir() if path.is_file()) > 2_000_000:
        raise ValueError("Diagnostic exceeds its 2 MB artifact budget")
    print(json.dumps({"numerical_controls_passed": unchanged, "wall_seconds": report["wall_seconds"],
                      "summary": str(args.output / "summary.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
