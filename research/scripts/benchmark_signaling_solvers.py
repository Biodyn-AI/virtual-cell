#!/usr/bin/env python3
"""Bounded sparse-BDF prototype against retained unchanged-model CVODE traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import roadrunner
import scipy
from scipy.sparse import save_npz
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.signaling import LIGANDS, SPARCED_BASE, inspect_sbml_units, upstream_test_protocol
from vhcell.signaling_sparse import ConcentrationRHS, gene_pool_diagnostics, integrate_sparse, verify_sparsity

MODEL_SHA256 = "b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def compare_trajectories(candidate, reference, columns):
    if candidate.shape != reference.shape or not np.allclose(candidate[:, 0], reference[:, 0], rtol=0, atol=1e-9):
        raise ValueError("Trajectory state order, shape and time grid must match")
    differences = np.abs(candidate[:, 1:] - reference[:, 1:])
    normalized = differences / (1e-6 + 0.005 * np.maximum(np.abs(candidate[:, 1:]), np.abs(reference[:, 1:])))
    worst = np.unravel_index(np.argmax(normalized), normalized.shape)
    return {"passed": bool(np.all(np.isfinite(normalized)) and np.max(normalized) <= 1),
            "maximum_normalized_error": float(np.max(normalized)),
            "maximum_absolute_difference_nM": float(np.max(differences)),
            "worst_state": columns[worst[1] + 1], "worst_time_s": float(candidate[worst[0], 0]),
            "threshold": "0.5% relative + 1e-6nM absolute, all floating species/all output times"}


def marker_diagnostics(trajectory, columns):
    """Report sampled marker maxima; these are not physical division events."""
    markers = {}
    for name in ("Mb", "ppERK", "ppAKT", "pS6K", "cPARP"):
        values = trajectory[:, columns.index(name)]
        peaks = find_peaks(values)[0]
        maximum = int(np.argmax(values))
        markers[name] = {
            "maximum_nM": float(values[maximum]), "maximum_time_hours": float(trajectory[maximum, 0] / 3600),
            "final_nM": float(values[-1]), "local_maximum_count": len(peaks),
            "local_maxima": [{"time_hours": float(trajectory[index, 0] / 3600), "concentration_nM": float(values[index])}
                             for index in peaks],
        }
    return {"markers": markers,
            "interpretation": "Sampled biochemical marker maxima; no division, lineage, or death-event inference",
            "local_peak_rule": "scipy.signal.find_peaks on all sampled values; no prominence filter or post-hoc threshold"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml"))
    parser.add_argument("--references", type=Path, default=Path("runs/signaling_baseline"))
    parser.add_argument("--protocol", choices=("smoke", "upstream_testmodel_72h"), default="smoke")
    parser.add_argument("--source-notebook", type=Path, default=Path("data/sparced/jupyter_notebooks/testModel.ipynb"))
    parser.add_argument("--jacobian", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--check-jacobian-step", action="store_true",
                        help="Repeat the tight fixed-Jacobian run with half the declared perturbation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.check_jacobian_step and args.jacobian != "fixed":
        parser.error("Jacobian-step convergence requires --jacobian fixed")
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if shutil.disk_usage(args.model.parent).free < 1024 ** 3:
        raise RuntimeError("Preserving at least1GiB free disk is required")
    if checksum(args.model) != MODEL_SHA256:
        raise ValueError("SBML differs from the retained native-reference model")
    units = inspect_sbml_units(args.model)
    if not units["concentrations_are_nM"] or not units["time_is_seconds"]:
        raise ValueError("This benchmark requires the audited native nM/second units")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    reference_records = {}
    if args.protocol == "upstream_testmodel_72h":
        protocol = upstream_test_protocol(json.loads(args.source_notebook.read_text()))
        protocol.update({"source_notebook_sha256": checksum(args.source_notebook),
                         "source_url": SPARCED_BASE + "jupyter_notebooks/testModel.ipynb"})
        times = np.linspace(0, protocol["duration_hours"] * 3600, protocol["output_points"])
        initial_ligands = protocol["ligand_concentrations_nM"]
        reference_names = ("published_protocol",)
    else:
        protocol = {"name": "smoke", "duration_hours": 1, "output_points": 121,
                    "initialization": "Native SBML initial states with only the listed ligand concentrations overridden"}
        times = np.linspace(0, 3600, 121)
        initial_ligands = {name: 1.0 if name == "E" else 0.0 for name in LIGANDS}
        reference_names = ("egf_1nM", "egf_1nM_tight")
    for name in reference_names:
        path = args.references / (name + ".npz")
        with np.load(path) as archive:
            reference_records[name] = {"trajectory": archive["trajectory"].copy(),
                                       "columns": archive["columns"].tolist(), "sha256": checksum(path)}
    sbml = args.model.read_text()
    rhs = ConcentrationRHS(sbml, initial_ligands)
    columns = ["time_s", *rhs.species]
    for record in reference_records.values():
        if record["columns"] != columns:
            raise ValueError("Native-reference species order does not match the JIT model")
        if not np.allclose(rhs.initial_state, record["trajectory"][0, 1:], rtol=0, atol=1e-12):
            raise ValueError("Native-reference initial concentrations differ")
        if record["trajectory"].shape[0] != len(times) or not np.allclose(record["trajectory"][:, 0], times, rtol=0, atol=1e-9):
            raise ValueError("Native-reference time grid differs from the verified source protocol")
    save_npz(args.output / "jacobian_sparsity.npz", rhs.sparsity)
    # Audit every column at the actual initial state and a reproducible nearby
    # positive state, with an explicit time value for time-dependent rates.
    pattern_checks = {"initial": verify_sparsity(rhs, rhs.initial_state, 0, rhs.sparsity)}
    rng = np.random.default_rng(20261116)
    nearby = np.maximum(rhs.initial_state, 1e-8) * rng.uniform(0.95, 1.05, len(rhs.species))
    pattern_checks["nearby_positive"] = verify_sparsity(rhs, nearby, 30, rhs.sparsity)
    manifest = {
        "stage": "unchanged_native_model_sparse_solver_prototype",
        "model_path": str(args.model.resolve()), "model_sha256": MODEL_SHA256,
        "initial_ligand_concentrations_nM": initial_ligands,
        "protocol": protocol,
        "duration_seconds": float(times[-1]), "output_points": len(times),
        "state_count": len(rhs.species), "reaction_count": rhs.roadrunner.model.getNumReactions(),
        "jacobian_nonzero_pattern_entries": rhs.sparsity.nnz,
        "jacobian_pattern_density": rhs.sparsity.nnz / len(rhs.species) ** 2,
        "pattern_checks": pattern_checks,
        "reference_files_sha256": {name: item["sha256"] for name, item in reference_records.items()},
        "code_sha256": {"signaling_sparse.py": checksum(Path(__file__).resolve().parents[1] / "src/vhcell/signaling_sparse.py"),
                        "benchmark_signaling_solvers.py": checksum(Path(__file__).resolve())},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "roadrunner": roadrunner.__version__,
                        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")},
        "comparison_scope": "All1196 floating species at all output times of the explicitly named protocol",
        "dense_reference_policy": "Retained CVODE remains authoritative; no default backend substitution",
        "jacobian_mode": args.jacobian,
    }
    write_json(args.output / "manifest.json", manifest)
    if not all(check["passed"] for check in pattern_checks.values()):
        raise RuntimeError("Structural Jacobian pattern failed a finite-difference audit")
    simulations = {}
    jacobian_step = float(np.sqrt(np.finfo(float).eps))
    run_specs = [("bdf_sparse", 1e-7, jacobian_step), ("bdf_sparse_tight", 1e-9, jacobian_step)]
    if args.check_jacobian_step:
        run_specs.append(("bdf_sparse_tight_half_jacobian_step", 1e-9, jacobian_step / 2))
    for label, tolerance, step in run_specs:
        print(f"Starting {label}", flush=True)
        simulation = integrate_sparse(rhs, times, tolerance, 1e-12,
                                      jacobian_mode=args.jacobian, jacobian_relative_step=step)
        trajectory = simulation.pop("trajectory")
        np.savez_compressed(args.output / (label + ".npz"), trajectory=trajectory, columns=columns)
        simulation["comparisons"] = {name: compare_trajectories(trajectory, item["trajectory"], columns)
                                     for name, item in reference_records.items()}
        simulation["gene_pool_conservation"] = gene_pool_diagnostics(sbml, trajectory, columns)
        simulation["marker_diagnostics"] = marker_diagnostics(trajectory, columns)
        simulation["passed"] = (simulation["success"] and simulation["all_finite"]
                                 and simulation["minimum_concentration"] >= -1e-9
                                 and simulation["gene_pool_conservation"]["passed"]
                                 and all(item["passed"] for item in simulation["comparisons"].values()))
        simulations[label] = {"trajectory": trajectory, "statistics": simulation}
        write_json(args.output / (label + ".json"), simulation)
        print(json.dumps({"label": label, **simulation}), flush=True)
    convergence = compare_trajectories(simulations["bdf_sparse"]["trajectory"],
                                      simulations["bdf_sparse_tight"]["trajectory"], columns)
    step_convergence = (compare_trajectories(simulations["bdf_sparse_tight"]["trajectory"],
                                            simulations["bdf_sparse_tight_half_jacobian_step"]["trajectory"], columns)
                        if args.check_jacobian_step else None)
    summary = {**manifest, "simulations": {name: item["statistics"] for name, item in simulations.items()},
               "tolerance_convergence_all_states": convergence,
               "jacobian_step_convergence_all_states": step_convergence,
               "total_wall_seconds": time.monotonic() - started,
               "passed": (all(item["statistics"]["passed"] for item in simulations.values()) and convergence["passed"]
                           and (step_convergence is None or step_convergence["passed"])),
               "limitation": "Numerical agreement in one native context is not experimental biological validation."}
    write_json(args.output / "summary.json", summary)
    artifact_bytes = sum(path.stat().st_size for path in args.output.iterdir() if path.is_file())
    if artifact_bytes > 25 * 1024 ** 2:
        raise RuntimeError("Prototype artifact footprint exceeded25MiB")
    print(json.dumps({"output": str(args.output), "passed": summary["passed"],
                      "wall_seconds": summary["total_wall_seconds"], "artifact_bytes": artifact_bytes}), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
