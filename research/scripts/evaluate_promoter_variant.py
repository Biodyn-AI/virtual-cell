#!/usr/bin/env python3
"""Evaluate an isolated promoter per-second hypothesis without fitting parameters."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from vhcell.promoter_variant import NATIVE_SHA256, create_candidate
from vhcell.signaling import LIGANDS, validate_trajectory, inspect_sbml_units
from vhcell.signaling_sparse import ConcentrationRHS, gene_pool_diagnostics, integrate_sparse


def save_simulation(output, label, simulation, sbml):
    if not simulation["success"]:
        raise ValueError(f"{label} integration did not finish: {simulation['message']}")
    trajectory, columns = simulation["trajectory"], simulation["columns"]
    audit = validate_trajectory(trajectory)
    pools = gene_pool_diagnostics(sbml, trajectory, columns)
    if not audit["passed"] or not pools["passed"]:
        raise ValueError(f"{label} failed finite/nonnegative or conserved-pool checks")
    path = output / f"{label}.npz"
    np.savez_compressed(path, trajectory=trajectory, columns=columns)
    metadata = {key: value for key, value in simulation.items() if key not in {"trajectory", "columns"}}
    metadata.update({"audit": audit, "gene_pools": pools,
                     "trajectory_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "path": str(path)})
    return metadata


def differences(reference, candidate):
    if set(reference["columns"]) != set(candidate["columns"]):
        raise ValueError("Comparison species sets differ")
    columns = reference["columns"]
    values = candidate["trajectory"][:, [candidate["columns"].index(identifier) for identifier in columns]]
    baseline = reference["trajectory"]
    if not np.array_equal(baseline[:, 0], values[:, 0]):
        raise ValueError("Comparison time grids differ")
    absolute = np.abs(values[:, 1:] - baseline[:, 1:])
    normalized = absolute / (1e-6 + 0.005 * np.maximum(np.abs(baseline[:, 1:]), np.abs(values[:, 1:])))
    worst_row, worst_column = np.unravel_index(np.argmax(normalized), normalized.shape)
    per_state = {identifier: {"maximum_absolute_difference_nM": float(np.max(absolute[:, index])),
                              "final_signed_difference_nM": float(values[-1, index + 1] - baseline[-1, index + 1]),
                              "maximum_normalized_difference": float(np.max(normalized[:, index]))}
                 for index, identifier in enumerate(columns[1:])}
    gene_pools = {}
    for identifier in columns[1:]:
        if identifier.startswith("ag_"):
            gene = identifier[3:]
            on, off = columns.index(identifier), columns.index("ig_" + gene)
            original_pool = baseline[:, on] + baseline[:, off]
            candidate_pool = values[:, on] + values[:, off]
            gene_pools[gene] = {"maximum_total_pool_difference_nM": float(np.max(np.abs(candidate_pool - original_pool))),
                                "maximum_active_difference_nM": per_state[identifier]["maximum_absolute_difference_nM"],
                                "maximum_inactive_difference_nM": per_state["ig_" + gene]["maximum_absolute_difference_nM"]}
    return {"all_species_compared": len(columns) - 1, "time_grids_equal": True,
            "initial_states_exactly_equal": bool(np.array_equal(baseline[0, 1:], values[0, 1:])),
            "maximum_absolute_difference_nM": float(np.max(absolute)),
            "maximum_normalized_difference": float(np.max(normalized)),
            "normalization": "0.5% relative + 1e-6 nM absolute; descriptive, not a biological acceptance test",
            "worst_normalized_species": columns[worst_column + 1], "worst_time_seconds": float(baseline[worst_row, 0]),
            "per_state": per_state, "gene_pool_comparison": gene_pools}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path("data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml"))
    parser.add_argument("--output", type=Path, default=Path("runs/promoter_variant"))
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    # Every experiment keeps its original evidence and must use a fresh folder.
    args.output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(args.output).free < 1_100_000_000:
        raise ValueError("Preserve at least 1 GB free disk, with a buffer for bounded artifacts")
    started = time.monotonic()
    candidate_path, manifest = create_candidate(args.native, args.output / "promoter_per_second_candidate_v1.xml")
    units = inspect_sbml_units(candidate_path)
    if not units["concentrations_are_nM"] or not units["time_is_seconds"]:
        raise ValueError("Candidate cannot be labeled nM and seconds")
    if args.build_only:
        print(json.dumps({key: value for key, value in manifest.items() if key != "changes"}, indent=2))
        return
    ligands = {identifier: 1.0 if identifier == "E" else 0.0 for identifier in LIGANDS}
    texts = {"native": args.native.read_text(), "candidate": candidate_path.read_text()}
    times = np.linspace(0, 3600, 121)
    simulations, metrics = {}, {}
    promoter_control = None
    initial_map = None
    for label, tolerance in [("native", 1e-7), ("candidate", 1e-7), ("candidate_tight", 1e-9)]:
        print(f"Compiling and evaluating {label}", flush=True)
        rhs = ConcentrationRHS(texts["native" if label == "native" else "candidate"], ligands)
        current_map = dict(zip(rhs.species, rhs.initial_state))
        if initial_map is None:
            initial_map = current_map
        elif current_map != initial_map:
            raise ValueError("Candidate initial concentrations differ from native")
        if label == "candidate":
            # Direct non-equilibrium RHS isolates the intended promoter time scale.
            # This state is a diagnostic probe, never the simulation initial state.
            active, inactive = rhs.species.index("ag_TP53"), rhs.species.index("ig_TP53")
            probe = rhs.initial_state.copy()
            total = float(probe[active] + probe[inactive])
            probe[active], probe[inactive] = 0, total
            rate = rhs(0, probe)
            activation = next(change["parameter_value"] for change in manifest["changes"] if change["reaction"] == "vGac1")
            expected = activation * total
            if not np.isclose(rate[active], expected, rtol=1e-10, atol=1e-15) or not np.isclose(rate[inactive], -expected, rtol=1e-10, atol=1e-15):
                raise ValueError("Candidate TP53 all-off RHS does not match per-second convention")
            promoter_control = {"state": "TP53 all-off diagnostic only", "total_nM": total,
                                "observed_active_derivative_nM_per_second": float(rate[active]),
                                "expected_source_convention_nM_per_second": expected}
            rhs(0, rhs.initial_state)
        simulation = integrate_sparse(rhs, times, relative_tolerance=tolerance,
                                      absolute_tolerance=1e-12, jacobian_mode="fixed")
        metrics[label] = save_simulation(args.output, label, simulation, texts["native" if label == "native" else "candidate"])
        simulations[label] = simulation
        del rhs
    comparison = differences(simulations["native"], simulations["candidate"])
    convergence = differences(simulations["candidate"], simulations["candidate_tight"])
    unchanged = hashlib.sha256(args.native.read_bytes()).hexdigest() == NATIVE_SHA256
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "research_hypothesis_evaluation_not_experimental_validation",
              "native_model_sha256": NATIVE_SHA256,
              "candidate_model_sha256": manifest["candidate_model_sha256"],
              "declared_units": units,
              "protocol": {"duration_seconds": 3600, "output_points": 121, "ligands_nM": ligands,
                           "initialization": "Identical native generated defaults with only ligand overrides; no preconditioning",
                           "solver": "RoadRunner concentration RHS, SciPy BDF with bounded fixed sparse finite-difference Jacobian"},
              "simulations": metrics, "candidate_vs_native": comparison,
              "candidate_tolerance_control": convergence, "tp53_all_off_rhs_control": promoter_control,
              "native_file_unchanged": unchanged, "wall_seconds": time.monotonic() - started,
              "limitations": manifest["limitations"] + ["Near-stationary promoter initialization can hide switching-time differences",
                                                        "Native AMICI and independent experimental comparisons remain outstanding"]}
    report["numerical_controls_passed"] = unchanged and comparison["initial_states_exactly_equal"] and convergence["maximum_normalized_difference"] <= 1
    report_path = args.output / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    total_bytes = sum(path.stat().st_size for path in args.output.iterdir() if path.is_file())
    if total_bytes > 10_000_000:
        raise ValueError(f"Candidate artifacts exceed 10 MB: {total_bytes}")
    print(json.dumps({"evaluation": str(report_path), "numerical_controls_passed": report["numerical_controls_passed"],
                      "candidate_vs_native_maximum_absolute_nM": comparison["maximum_absolute_difference_nM"],
                      "candidate_convergence_maximum_normalized": convergence["maximum_normalized_difference"],
                      "artifact_bytes": total_bytes, "wall_seconds": report["wall_seconds"]}, indent=2), flush=True)
    if not report["numerical_controls_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
