#!/usr/bin/env python3
"""Validate an observation-only full-length-chain release counter."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import vhcell.translation as native_adapter
from vhcell.translation import simulate_trajectory
from vhcell.translation_completions import (
    RSNAP_PIN, compile_observer, expected_completion_mean, first_completion_time,
    prepare_observer_sources, simulate_completions,
)
from reproduce_translation import ASSETS, EIGEN_PIN


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")


def verify_eigen_inputs(directory):
    """Reauthenticate the existing vendored inputs; there is no fetch fallback."""
    manifest_path = directory / "source_manifest.json"
    content = manifest_path.read_bytes()
    manifest = json.loads(content)
    file_map_sha256 = hashlib.sha256(json.dumps(manifest["file_sha256"], sort_keys=True).encode()).hexdigest()
    if (manifest["commit"] != EIGEN_PIN
            or manifest["archive_sha256"] != "0c8c490764f9c2a793133491adca0cd073b73e0bde965c68cbe58d91b5ed4261"
            or len(manifest["file_sha256"]) != 344
            or file_map_sha256 != "24890d18ffdbbaf692f58544f559ac2c1216362992a049ba613768dbd0a413e1"):
        raise ValueError("Eigen manifest differs from the pinned existing baseline subset")
    for relative, checksum in manifest["file_sha256"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or digest(directory / path) != checksum:
            raise ValueError(f"Eigen input differs from its pinned manifest: {relative}")
    return {"commit": EIGEN_PIN, "archive_sha256": manifest["archive_sha256"], "verified_files": 344,
            "source_manifest_path": str(manifest_path.resolve()),
            "source_manifest_sha256": hashlib.sha256(content).hexdigest(),
            "file_snapshot_sha256": file_map_sha256}


def edge_controls(library, native_library=None):
    options = {"initiation": 0.5, "termination": 1.0, "seed": 17}
    event = first_completion_time(library, **options)
    before, after = np.nextafter(event, -np.inf), np.nextafter(event, np.inf)
    cases = [("interior_equal_time", [0, before, event, after], [0, 0, 1, 1]),
             ("exact_final_time", [0, before, event], [0, 0, 1]),
             ("beyond_final_time", [0, before], [0, 0])]
    outcomes = []
    for label, times, expected in cases:
        observed = simulate_completions(library, [5], times, [1], **options)
        if not np.array_equal(observed["completed_chain_counts"], expected):
            raise RuntimeError(f"Completion event/horizon control failed: {label}")
        equal = None
        if native_library is not None:
            equal = np.array_equal(observed["probe_counts"], simulate_trajectory(native_library, [5], times, [1], **options))
            if not equal:
                raise RuntimeError("Observer changed an original boundary-time probe sample")
        outcomes.append({"case": label, "counts": observed["completed_chain_counts"].tolist(),
                         "native_probe_exactly_equal": bool(equal) if equal is not None else None})
    return {"first_completion_time_seconds": event, "cases": outcomes, "passed": True}


def sanitizer_smoke(library):
    cases = []
    for length, footprint, initiation, seed in ((1, 9, 0.5, 17), (40, 1, 2.0, 17),
                                                (40, 1, 2.0, 20261130), (465, 9, 0.03, 17)):
        observed = simulate_completions(library, np.full(length, 5.0), np.arange(101.0), np.ones(length),
                                        initiation=initiation, footprint=footprint, seed=seed)
        cases.append({"codons": length, "footprint": footprint, "seed": seed,
                      "final_completed_chains": int(observed["completed_chain_counts"][-1])})
    return {"passed": True, "cases": cases, "event_horizon_controls": edge_controls(library)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-data", type=Path, default=Path("artifacts/translation"))
    parser.add_argument("--baseline-report", type=Path, default=Path("results/translation_baseline.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-library", type=Path)
    parser.add_argument("--prior-partial-output", type=Path,
                        help="Verify retained valid low-density probe traces from a failed earlier attempt")
    args = parser.parse_args()
    if args.smoke_library is not None:
        print(json.dumps(sanitizer_smoke(args.smoke_library)))
        return 0
    if args.output is None:
        parser.error("A fresh --output directory is required")
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if shutil.disk_usage(args.native_data).free < 1_100_000_000:
        raise RuntimeError("Preserve1GB free disk with an observer-artifact buffer")
    project_bytes = int(subprocess.check_output(["du", "-sb", str(Path.cwd())], text=True).split()[0])
    if project_bytes + 15 * 1024 ** 2 >= 1_000_000_000:
        raise RuntimeError("The project must remain below1GB")
    baseline = json.loads(args.baseline_report.read_text())
    if baseline["source"]["commit"] != RSNAP_PIN:
        raise ValueError("Baseline report belongs to a different native source")
    native_library = Path(baseline["build"]["library"])
    if digest(native_library) != baseline["build"]["library_sha256"]:
        raise ValueError("Native baseline library differs from its recorded hash")
    native_dir = args.native_data / "native"
    native_paths = [native_dir / name for name in ("ssa_translation_c_w_lowmem.cpp", "ssa_translation_c_w_lowmem.h",
                                                  "elongationrates.txt", "probe_design.txt", "LICENCE.txt")]
    for path in native_paths:
        content = path.read_bytes()
        _, size, git_blob = ASSETS[path.name]
        if len(content) != size or hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != git_blob:
            raise ValueError(f"Unpinned native source/fixture: {path.name}")
    native_paths += [native_library, Path(native_adapter.__file__)]
    native_snapshot = {str(path.resolve()): digest(path) for path in native_paths}
    eigen_inputs = verify_eigen_inputs(args.native_data / "eigen3")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    seeds = list(range(20261116, 20261180))
    control_seeds = list(range(20270000, 20270512))
    protocol = {
        "stage": "declared_before_observer_simulations", "native_source_commit": RSNAP_PIN,
        "comparison_seeds": seeds, "probe_scenarios": ["source_example", "half_initiation", "half_elongation", "crowded_short"],
        "single_codon": {"initiation_per_second": 0.03, "termination_per_second": 0.06,
                         "recorded_elapsed_seconds": [0, 25, 100, 400], "independent_seeds": control_seeds,
                         "acceptance": "Each finite-horizon mean count within5 Monte Carlo standard errors; time0 exactly0"},
        "observable": "Cumulative released full-length polypeptide chains per transcript; no folding, maturation, processing or functional activity inferred",
        "comparison_scope": "Probe arrays must be bitwise identical for all64 seeds in each declared scenario",
        "no_added_resources": ["ATP costs", "tRNA costs", "finite ribosome pool", "causal cellular feedback"],
        "native_files_sha256_before": native_snapshot,
        "eigen_inputs_before": eigen_inputs,
        "prior_valid_probe_regression": str(args.prior_partial_output.resolve()) if args.prior_partial_output else None,
        "observer_module_sha256": digest(Path(__file__).resolve().parents[1] / "src/vhcell/translation_completions.py"),
        "runner_sha256": digest(Path(__file__).resolve()),
    }
    write_json(args.output / "protocol.json", protocol)
    protocol_sha256 = digest(args.output / "protocol.json")
    source = prepare_observer_sources(native_dir, args.output / "instrumented")
    build = compile_observer(args.output / "instrumented", args.native_data, args.output / "build_normal")
    sanitized = compile_observer(args.output / "instrumented", args.native_data, args.output / "build_asan", sanitized=True)
    asan_runtime = subprocess.check_output(["g++", "-print-file-name=libasan.so"], text=True).strip()
    if not Path(asan_runtime).is_file():
        raise RuntimeError("Existing compiler ASan runtime is unavailable")
    child_env = dict(os.environ, LD_PRELOAD=asan_runtime, ASAN_OPTIONS="detect_leaks=0:abort_on_error=1",
                     UBSAN_OPTIONS="halt_on_error=1")
    checked = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--smoke-library", sanitized["library"]],
                             capture_output=True, text=True, env=child_env, timeout=60)
    sanitizer = {"passed": checked.returncode == 0, "returncode": checked.returncode,
                 "stdout": checked.stdout, "stderr": checked.stderr}
    write_json(args.output / "sanitizer.json", sanitizer)
    if not sanitizer["passed"]:
        raise RuntimeError("Observer sanitizer smoke failed; original native sources remain unchanged")
    parameters = np.loadtxt(native_dir / "elongationrates.txt")
    rates, termination = parameters[1:-1], float(parameters[-1])
    probe = np.loadtxt(native_dir / "probe_design.txt")
    times = np.linspace(0, 1000, 1000)
    cases = [("source_example", rates, probe, times, 0.03, termination, 9),
             ("half_initiation", rates, probe, times, 0.015, termination, 9),
             ("half_elongation", rates * 0.5, probe, times, 0.03, termination, 9),
             ("crowded_short", np.full(40, 5.0), np.ones(40), np.arange(101.0), 2.0, 10.0, 1)]
    scenarios = {}
    for label, case_rates, case_probe, case_times, initiation, release, footprint in cases:
        probes, completions = [], []
        for seed in seeds:
            options = {"initiation": initiation, "termination": release, "footprint": footprint, "seed": seed}
            original = simulate_trajectory(native_library, case_rates, case_times, case_probe, **options)
            observed = simulate_completions(build["library"], case_rates, case_times, case_probe, **options)
            if not np.array_equal(original, observed["probe_counts"]):
                np.savez_compressed(args.output / (label + "_probe_mismatch.npz"), native_probe=original,
                                    observer_probe=observed["probe_counts"],
                                    completed_chain_counts=observed["completed_chain_counts"], seed=seed, times=case_times)
                raise RuntimeError(f"Observer changed native probe trajectory: {label}, seed{seed}")
            probes.append(observed["probe_counts"]);completions.append(observed["completed_chain_counts"])
        probes, completions = np.stack(probes), np.stack(completions)
        path = args.output / (label + ".npz")
        np.savez_compressed(path, probe_counts=probes, completed_chain_counts=completions, times=case_times, seeds=seeds)
        prior_equal = None
        if args.prior_partial_output is not None and label != "crowded_short":
            with np.load(args.prior_partial_output / (label + ".npz")) as prior:
                prior_equal = (np.array_equal(prior["probe_counts"], probes)
                               and np.array_equal(prior["times"], case_times) and np.array_equal(prior["seeds"], seeds))
            if not prior_equal:
                raise RuntimeError(f"Valid retained low-density probe traces changed after adapter hardening: {label}")
        scenarios[label] = {"independent_seeds": len(seeds), "all_native_probe_samples_bitwise_equal": True,
                            "valid_prior_partial_probe_samples_bitwise_equal": bool(prior_equal) if prior_equal is not None else None,
                            "recorded_points": len(case_times), "completion_dtype": str(completions.dtype),
                            "mean_final_completed_chains": float(completions[:, -1].mean()),
                            "final_count_mc_standard_error": float(completions[:, -1].std(ddof=1) / np.sqrt(len(seeds))),
                            "trajectory_sha256": digest(path)}
        if label != "crowded_short":
            mean_probe = float(probes[:, np.searchsorted(case_times, 500):].mean(axis=1).mean())
            original_mean = baseline["scenarios"][label]["mean"]
            if not np.isclose(mean_probe, original_mean, rtol=0, atol=1e-12):
                raise RuntimeError(f"Original baseline probe mean changed after adapter hardening: {label}")
            scenarios[label].update({"original_baseline_mean_probe_count": original_mean,
                                     "recomputed_mean_probe_count_after_500s": mean_probe,
                                     "original_baseline_mean_reproduced": True})
        print(json.dumps({"scenario": label, **scenarios[label]}), flush=True)
    finite_times = np.array([0.0, 25.0, 100.0, 400.0])
    one_codon = np.stack([simulate_completions(build["library"], [5], finite_times, [1], initiation=0.03,
                                              termination=0.06, seed=seed)["completed_chain_counts"]
                         for seed in control_seeds])
    expected = expected_completion_mean(finite_times, initiation=0.03, termination=0.06)
    means = one_codon.mean(axis=0)
    standard_errors = one_codon.std(axis=0, ddof=1) / np.sqrt(len(control_seeds))
    accepted = np.abs(means - expected) <= 5 * standard_errors
    np.savez_compressed(args.output / "single_codon_control.npz", completed_chain_counts=one_codon,
                        elapsed_seconds=finite_times, seeds=control_seeds)
    write_json(args.output / "single_codon_control.json", {
        "elapsed_seconds": finite_times.tolist(), "expected_mean_counts": expected.tolist(),
        "observed_mean_counts": means.tolist(), "mc_standard_errors": standard_errors.tolist(),
        "within_predeclared_5_mcse": accepted.tolist(), "independent_trajectories": len(control_seeds)})
    if not np.all(accepted):
        raise RuntimeError("Predeclared one-codon finite-horizon5MCSE criterion failed; counts/metrics preserved")
    zero = simulate_completions("/not/loaded.so", [5], [0, 1, 2], [1], initiation=0)
    zero_passed = bool(np.all(zero["probe_counts"] == 0) and np.all(zero["completed_chain_counts"] == 0))
    edges = edge_controls(build["library"], native_library)
    native_unchanged = all(digest(Path(path)) == checksum for path, checksum in native_snapshot.items())
    eigen_unchanged = verify_eigen_inputs(args.native_data / "eigen3") == eigen_inputs
    artifact_bytes = sum(path.stat().st_size for path in args.output.rglob("*") if path.is_file())
    if artifact_bytes > 15 * 1024 ** 2:
        raise RuntimeError("New observer artifacts exceeded15MiB")
    report = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "observation_only_completion_count_integration_readiness_not_biological_validation",
        "passed": bool(zero_passed and native_unchanged and eigen_unchanged and np.all(accepted)),
        "protocol_sha256": protocol_sha256, "source_manifest": source, "build": build, "sanitized_build": sanitized,
        "sanitizer": sanitizer, "probe_invariance": scenarios,
        "single_codon_control": {"elapsed_seconds": finite_times.tolist(), "expected_mean_counts": expected.tolist(),
                                 "observed_mean_counts": means.tolist(), "mc_standard_errors": standard_errors.tolist(),
                                 "within_predeclared_5_mcse": accepted.tolist(), "independent_trajectories": len(control_seeds)},
        "event_horizon_controls": edges, "zero_initiation_absorbing": zero_passed,
        "native_files_sha256_before": native_snapshot, "all_native_files_unchanged": native_unchanged,
        "eigen_inputs": eigen_inputs, "all_eigen_inputs_unchanged": eigen_unchanged,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None},
        "artifact_bytes_before_report": artifact_bytes, "wall_seconds": time.monotonic() - started,
        "scope": "One empty-initial transcript, constant native initiation/elongation/termination; released full-length chains are distinct from nascent probe counts and functional mature protein.",
        "limitations": ["Native implementation fixture is not calibrated MCF10A biology",
                        "No protein folding, processing, functional maturation or cellular concentration inferred",
                        "No ATP/tRNA costs, finite ribosome competition or cross-model causal feedback enabled",
                        "Monte Carlo uncertainty excludes kinetic-parameter and biological uncertainty"],
    }
    write_json(args.output / "summary.json", report)
    if sum(path.stat().st_size for path in args.output.rglob("*") if path.is_file()) > 15 * 1024 ** 2:
        raise RuntimeError("Observer artifacts including the report exceeded15MiB")
    print(json.dumps({"output": str(args.output), "passed": report["passed"],
                      "single_codon": report["single_codon_control"], "native_unchanged": native_unchanged,
                      "wall_seconds": report["wall_seconds"]}, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
