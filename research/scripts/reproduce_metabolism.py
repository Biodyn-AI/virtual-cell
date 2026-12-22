#!/usr/bin/env python3
"""Reproduce pinned human metabolic baselines; run on the remote workspace.

The MCF10A model is a published constrained steady-state model. Agreement with
its published solution is numerical reproduction, not held-out prediction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
import time
import urllib.request

import cobra
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.metabolism import (
    close_uptakes,
    closed_system_atp_check,
    matching_exchanges,
    objective_interval,
    objective_matches_reference,
    perturbation_controls,
    structural_report,
)

HUMAN_GEM_PIN = "6812be2a5c1504a89ea9e84d770786a84f5f3ce2"
REGP_PIN = "a5b70ce87e1ffa8b801e089dc2e76ef6f8dbd49e"
ASSETS = {
    "human2.xml": ("SysBioChalmers/Human-GEM", HUMAN_GEM_PIN, "model/Human-GEM.xml", 50689543, "b5cecde878096546f819491be38ce274777e981d"),
    "human2_tasks.txt": ("SysBioChalmers/Human-GEM", HUMAN_GEM_PIN, "data/metabolicTasks/metabolicTasks_Essential.txt", 18197, "31bc202c3acf4b790065bd394473fe4f8a5978cf"),
    "human2_LICENSE.md": ("SysBioChalmers/Human-GEM", HUMAN_GEM_PIN, "LICENSE.md", 17068, "d7244c0d623e30a760d098e4ed829f4fc37ac262"),
    "mcf10a_regp20.mat": ("Radboud-YuLab/FluxProfilingREGP", REGP_PIN, "models/GP_model_20perc_bounds.mat", 10461146, "0d6cc80b7e1907728bc27bf01f2a825cd9c28096"),
    "mcf10a_reference.csv": ("Radboud-YuLab/FluxProfilingREGP", REGP_PIN, "data/growth_rate_simulations/output/measured_fluxes_20_bounds.csv", 505, "776a30e30b5c676cb8cc70240e67eadd1df623bf"),
    "mcf10a_exchanges.csv": ("Radboud-YuLab/FluxProfilingREGP", REGP_PIN, "data/exchange_fluxes/output/exch_fluxes_MCF10A_NCI60.csv", 2952, "0580ceb75c85a8f8efdabce1a8fdffc0e06b7a21"),
    "mcf10a_LICENSE": ("Radboud-YuLab/FluxProfilingREGP", REGP_PIN, "LICENSE", 7048, "0e259d42c996742e9e3cba14c677129b2c1b6311"),
}


def acquire_asset(name: str, directory: Path) -> dict:
    """Download one pinned input, verifying byte count and available Git blob id."""
    repository, commit, relative_path, expected_size, expected_git_sha = ASSETS[name]
    url = f"https://raw.githubusercontent.com/{repository}/{commit}/{relative_path}"
    path = directory / name
    if not path.is_file():
        temporary = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=90) as response, temporary.open("wb") as target:
            while block := response.read(1024 * 1024):
                target.write(block)
        temporary.replace(path)
    content = path.read_bytes()
    git_sha = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if expected_size is not None and len(content) != expected_size:
        raise ValueError(f"Incorrect size for {path}: {len(content)} != {expected_size}")
    if expected_git_sha is not None and git_sha != expected_git_sha:
        raise ValueError(f"Incorrect Git blob SHA1 for {path}: {git_sha}")
    return {"path": str(path.resolve()), "url": url, "repository": repository, "commit": commit,
            "bytes": len(content), "git_blob_sha1": git_sha, "sha256": hashlib.sha256(content).hexdigest()}


def apply_hams_regression_medium(model, tasks_path: Path) -> dict:
    """Port the upstream Human2 QC growth medium, not a physiological culture fit."""
    with tasks_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    inputs = []
    inside_growth_task = False
    for row in rows:
        if row.get("ID", "").strip():
            if inside_growth_task:
                break
            inside_growth_task = row["ID"].strip() == "GR"
        if inside_growth_task and row.get("IN", "").strip():
            inputs.extend(row["IN"].strip().split(";"))
    if not inputs:
        raise ValueError("The pinned essential task list contains no GR medium inputs.")
    close_uptakes(model)
    opened = {}
    unresolved = []
    for token in inputs:
        name, compartment = token.rsplit("[", 1)
        compartment = compartment.rstrip("]")
        matches = [reaction for reaction in matching_exchanges(model, (name,))
                   if next(iter(reaction.metabolites)).compartment == compartment]
        if not matches:
            unresolved.append(token)
        cap = 1000.0 if name in {"O2", "H2O"} else 1.0
        for reaction in matches:
            coefficient = next(iter(reaction.metabolites.values()))
            if coefficient < 0:
                reaction.lower_bound = -cap
            else:
                reaction.upper_bound = cap
            opened[reaction.id] = {"metabolite": token, "uptake_cap": cap}
    return {"opened": opened, "unresolved": unresolved,
            "interpretation": "Published QC medium: each nutrient capped at1, O2/H2O1000. Its growth objective is a model regression check, not a measured growth rate."}


def configure_solver(model) -> None:
    """Use the freely available GLPK backend and bounded individual LP solves."""
    model.solver = "glpk"
    model.solver.configuration.timeout = 60
    model.objective = model.reactions.get_by_id("MAR13082")
    model.objective_direction = "max"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for name in ASSETS:
        print(f"Acquiring/verifying {name}", file=sys.stderr, flush=True)
        provenance[name] = acquire_asset(name, args.data_dir)

    print("Loading Human2 SBML", file=sys.stderr, flush=True)
    human2 = cobra.io.read_sbml_model(str(args.data_dir / "human2.xml"))
    configure_solver(human2)
    human2_structure = structural_report(human2)
    medium = apply_hams_regression_medium(human2, args.data_dir / "human2_tasks.txt")
    human2_results = {
        "structure": human2_structure,
        "medium": medium,
        "controls": perturbation_controls(human2),
        "closed_system_atp": closed_system_atp_check(human2),
        "upstream_qc_growth_reference": 1.9022,
        "validation_class": "generic-model numerical and biochemical integrity controls",
    }

    # The published reference is rounded to four decimal places. A solver
    # failure or an objective outside that precision must fail the run gate.
    human2_results["qc_absolute_tolerance"] = 5e-5
    human2_results["upstream_qc_growth_reproduced"] = objective_matches_reference(
        human2_results["controls"]["baseline"], human2_results["upstream_qc_growth_reference"],
        absolute_tolerance=human2_results["qc_absolute_tolerance"])

    print("Loading published MCF10A REGP20 model", file=sys.stderr, flush=True)
    # The upstream MAT file is a saved workspace containing several models.
    # Loading only this variable avoids allocating the other models and arrays.
    variable_name = "GP_model_20perc_bounds"
    mat_data = scipy.io.loadmat(args.data_dir / "mcf10a_regp20.mat", variable_names=[variable_name])
    mcf10a = cobra.io.mat.from_mat_struct(mat_data[variable_name], model_id=variable_name)
    configure_solver(mcf10a)
    interval = objective_interval(mcf10a)
    with (args.data_dir / "mcf10a_reference.csv").open(newline="", encoding="utf-8-sig") as handle:
        reference = next(row for row in csv.DictReader(handle) if row["Condition"] == "GP")
    minimum, maximum, measured = (float(reference[key]) for key in ("MinSolution", "MaxSolution", "GrowthRate"))
    observed_min, observed_max = (interval[key]["objective"] for key in ("minimum", "maximum"))
    reproduced = (observed_min is not None and observed_max is not None
                  and math.isclose(observed_min, minimum, abs_tol=1e-6)
                  and math.isclose(observed_max, maximum, rel_tol=1e-5, abs_tol=1e-6))
    # The older MAT export lacks HGNC names. Resolve the three controls only by
    # exact stable Ensembl ids from the pinned Human2 annotations; no model gene
    # or reaction is renamed, and no kinetic or regulatory link is inferred.
    gene_id_map = {}
    for symbol in ("GPI", "GAPDH", "CS"):
        matches = [gene for gene in human2.genes if gene.name == symbol]
        if len(matches) == 1:
            gene_id_map[symbol] = matches[0].id
    mcf10a_results = {
        "structure": structural_report(mcf10a),
        "growth_interval_per_hour": interval,
        "published_reference": {"minimum": minimum, "maximum": maximum, "measured_growth_per_hour": measured},
        "published_interval_reproduced": reproduced,
        "measured_growth_in_feasible_interval": observed_min is not None and observed_max is not None and observed_min <= measured <= observed_max,
        "controls": perturbation_controls(mcf10a, gene_id_map=gene_id_map),
        "gene_control_identity_reference": {"source": "exact stable gene ids from pinned Human2 geneProduct name annotations", "symbol_to_gene_id": gene_id_map},
        "closed_system_atp": closed_system_atp_check(mcf10a),
        "validation_class": "published constrained-model reproduction, not held-out validation",
        "qualifications": [
            "No observed-growth clamp is added. The different upstream ATPM model does clamp biomass and is intentionally not used.",
            "The saved upstream variant includes measured extracellular exchanges with20% flexibility.",
            "Upstream reconstruction selected exchange constraints after comparing measured and simulated values; methionine and valine were excluded. No additional filtering is performed here.",
            "A feasible interval containing observed growth is a consistency result, not an accurate point prediction.",
            "Dry mass397pg/cell is from the REGP study; it is not automatically transferable to a different MCF10A culture or signaling model.",
            "Fixed exchange fluxes can make nutrient-removal controls infeasible; infeasibility is reported rather than replaced by zero.",
        ],
    }
    passed = reproduced and not medium["unresolved"] and human2_results["upstream_qc_growth_reproduced"]
    result = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": time.time() - started,
        "environment": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ("cobra", "numpy", "scipy", "swiglpk")}},
        "provenance": provenance,
        "human2": human2_results,
        "mcf10a_regp20": mcf10a_results,
        "scope": "Separate metabolic baselines only. No signaling coupling, inferred kinetics, spatial dynamics, or comprehensive human-cell prediction is claimed.",
        "passed": bool(passed),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "published_interval_reproduced": reproduced,
                      "mcf10a_interval": interval, "human2_growth": human2_results["controls"]["baseline"]}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
