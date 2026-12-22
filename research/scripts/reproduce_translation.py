#!/usr/bin/env python3
"""Reproduce an unchanged, bounded native rSNAPsim translation backend."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.translation import compile_backend, prepare_inputs, simulate_trajectory, summarize_ensemble

RSNAP_PIN = "af3e496d5252e1d2e1da061277123233a5d609b4"
EIGEN_PIN = "3147391d946bb4b6c68edd901f2add6ac1f31f8c"
EIGEN_URL = f"https://gitlab.com/libeigen/eigen/-/archive/{EIGEN_PIN}/eigen-{EIGEN_PIN}.tar.gz"
SOURCE_ROOT = "rsnapsim/defunct/ssa_cpp/"
ASSETS = {
    "LICENCE.txt": ("LICENCE.txt", 1090, "37e5d3541267cacc8dded33358d34c421b91cc47"),
    "ssa_translation_c_w_lowmem.cpp": (SOURCE_ROOT + "ssa_translation_c_w_lowmem.cpp", 11076, "0ccde659d15239d94ba03d2073cd977aacb88ce5"),
    "ssa_translation_c_w_lowmem.h": (SOURCE_ROOT + "ssa_translation_c_w_lowmem.h", 477, "19fedf220670f2d6e2cef421092c05abba433d37"),
    "test_translation_ssa_lowmem.py": (SOURCE_ROOT + "test_translation_ssa_lowmem.py", 9961, "0d8d0e834b784e68160652912578fa1a826fd270"),
    "elongationrates.txt": (SOURCE_ROOT + "elongationrates.txt", 11655, "ea59fdcd7308028114e9b36ad5e03828392d3b9e"),
    "probe_design.txt": (SOURCE_ROOT + "probe_design.txt", 11625, "30fdf311b8bf3b952e75b08fd90d6d71f5783c6d"),
    "ivec_1000t": (SOURCE_ROOT + "ivec_1000t", 25025000, "34b4b849f5d404b8062fcd8ef79df871723b7c21"),
}


def acquire_asset(name: str, directory: Path) -> dict:
    """Acquire only exact pinned files; never clone the 235 MB history."""
    relative, expected_size, expected_blob = ASSETS[name]
    url = f"https://raw.githubusercontent.com/MunskyGroup/rSNAPsim/{RSNAP_PIN}/{relative}"
    target = directory / name
    if not target.is_file():
        with urllib.request.urlopen(url, timeout=90) as response:
            content = response.read(expected_size + 1)
        if len(content) != expected_size:
            raise ValueError(f"Incorrect byte count for {name}.")
        target.write_bytes(content)
    content = target.read_bytes()
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if len(content) != expected_size or blob != expected_blob:
        raise ValueError(f"Pinned source verification failed for {name}.")
    return {"path": str(target.resolve()), "source_path": relative, "url": url,
            "bytes": len(content), "git_blob_sha1": blob,
            "sha256": hashlib.sha256(content).hexdigest()}


def acquire_eigen(directory: Path) -> dict:
    """Vendor the <=15 MiB header subset and notices, without system installation."""
    manifest_path = directory / "source_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["commit"] != EIGEN_PIN:
            raise ValueError("Eigen cache has a different pinned commit.")
        for relative, checksum in manifest["file_sha256"].items():
            if hashlib.sha256((directory / relative).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Eigen cache changed: {relative}")
        return manifest
    with urllib.request.urlopen(EIGEN_URL, timeout=90) as response:
        archive = response.read(8 * 1024 * 1024 + 1)
    if len(archive) > 8 * 1024 * 1024:
        raise ValueError("Eigen source archive exceeds its acquisition bound.")
    directory.mkdir(parents=True, exist_ok=True)
    checksums = {}
    total_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as handle:
        for member in handle.getmembers():
            if not member.isfile():
                continue
            relative = PurePosixPath(*PurePosixPath(member.name).parts[1:])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unexpected Eigen archive path.")
            if not (str(relative).startswith("Eigen/") or str(relative).startswith("COPYING.")):
                continue
            content = handle.extractfile(member).read()
            total_bytes += len(content)
            if total_bytes > 15 * 1024 * 1024:
                raise ValueError("Eigen headers exceed the approved 15 MiB bound.")
            target = directory / str(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            checksums[str(relative)] = hashlib.sha256(content).hexdigest()
    if "Eigen/Dense" not in checksums:
        raise ValueError("Eigen source archive lacks its Dense header.")
    manifest = {"repository": "libeigen/eigen", "version": "3.4.0", "commit": EIGEN_PIN,
                "url": EIGEN_URL, "archive_sha256": hashlib.sha256(archive).hexdigest(),
                "selected_bytes": total_bytes, "license": "MPL-2.0; additional source notices retained; compilation sets EIGEN_MPL2_ONLY",
                "file_sha256": checksums}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def smoke(library: Path) -> dict:
    """Exercise sparse and collision-rich supported paths under memory sanitizers."""
    results = []
    for length, footprint, initiation in ((1, 9, 0.5), (40, 1, 2.0), (465, 9, 0.03)):
        trace = simulate_trajectory(library, np.full(length, 5.0), np.arange(101.0), np.ones(length),
                                    initiation=initiation, footprint=footprint, seed=17)
        results.append({"length": length, "footprint": footprint, "max_signal": int(trace.max())})
    return {"supported_cases": results, "passed": True}


def ensemble(library, rates, times, probe, seeds, *, initiation, termination) -> np.ndarray:
    return np.stack([simulate_trajectory(library, rates, times, probe, initiation=initiation,
                                         termination=termination, seed=int(seed)) for seed in seeds])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-library", type=Path)
    args = parser.parse_args()
    if args.smoke_library:
        print(json.dumps(smoke(args.smoke_library)))
        return 0
    if args.data_dir is None or args.output is None:
        parser.error("--data-dir and --output are required for reproduction.")
    started = time.time()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    source_dir = args.data_dir / "native"
    source_dir.mkdir(exist_ok=True)
    provenance = {name: acquire_asset(name, source_dir) for name in ASSETS}
    eigen = acquire_eigen(args.data_dir / "eigen3")
    build = compile_backend(source_dir, args.data_dir, args.data_dir / "build")
    sanitized = compile_backend(source_dir, args.data_dir, args.data_dir / "build", sanitized=True)
    asan_runtime = subprocess.check_output(["g++", "-print-file-name=libasan.so"], text=True).strip()
    if not Path(asan_runtime).is_file():
        raise RuntimeError("The existing compiler does not provide an ASan runtime.")
    child_env = dict(os.environ, LD_PRELOAD=asan_runtime,
                     ASAN_OPTIONS="detect_leaks=0:abort_on_error=1", UBSAN_OPTIONS="halt_on_error=1")
    checked = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--smoke-library", sanitized["library"]],
                             capture_output=True, text=True, env=child_env, timeout=60)
    sanitizer_result = {"returncode": checked.returncode, "stdout": checked.stdout, "stderr": checked.stderr,
                        "passed": checked.returncode == 0}
    if checked.returncode:
        raise RuntimeError(f"Native backend sanitizer check failed:\n{checked.stderr}")

    parameters = np.loadtxt(source_dir / "elongationrates.txt")
    rates, termination = parameters[1:-1], float(parameters[-1])
    probe = np.loadtxt(source_dir / "probe_design.txt")
    times = np.linspace(0, 1000, 1000)
    seeds = np.arange(20261116, 20261116 + 64, dtype=np.int32)
    prepare_inputs(rates, times, probe, 0.03, termination, 9, int(seeds[0]))
    print(f"Running {len(seeds)} independent native traces per scenario, {len(rates)} codons", flush=True)
    scenarios = {}
    baseline = None
    for label, scale, initiation in (("source_example", 1.0, 0.03), ("half_initiation", 1.0, 0.015),
                                      ("half_elongation", 0.5, 0.03), ("zero_initiation", 1.0, 0.0)):
        traces = ensemble(build["library"], rates * scale, times, probe, seeds,
                          initiation=initiation, termination=termination)
        scenarios[label] = summarize_ensemble(traces, burnin_index=int(np.searchsorted(times, 500)))
        if label == "source_example":
            baseline = traces
    repeated = simulate_trajectory(build["library"], rates, times, probe, seed=int(seeds[0]), termination=termination)
    seed_reproduced = bool(np.array_equal(repeated, baseline[0]))
    golden = np.loadtxt(source_dir / "ivec_1000t")
    golden_summary = summarize_ensemble(golden, burnin_index=golden.shape[1] // 2)
    combined_error = np.hypot(scenarios["source_example"]["mean_standard_error"], golden_summary["mean_standard_error"])
    golden_comparison = {"reference": golden_summary,
                         "mean_difference": scenarios["source_example"]["mean"] - golden_summary["mean"],
                         "difference_standard_error": float(combined_error),
                         "interpretation": "Descriptive comparison with the native example fixture. Reference seed and exact generation settings are unspecified; not an independent experimental validation or a strict pass/fail gate."}
    # A one-codon transcript has the exact two-state occupancy lambda/(lambda+kt).
    short = ensemble(build["library"], [5.0], np.arange(2001.0), [1], seeds,
                     initiation=0.5, termination=1.0)
    short_summary = summarize_ensemble(short, burnin_index=200)
    expected_occupancy = 0.5 / 1.5
    short_passed = abs(short_summary["mean"] - expected_occupancy) <= 5 * short_summary["mean_standard_error"]
    zero_passed = scenarios["zero_initiation"]["mean"] == 0
    footprint_bytes = sum(path.stat().st_size for path in args.data_dir.rglob("*") if path.is_file())
    if footprint_bytes > 50 * 1024 * 1024:
        raise RuntimeError("Translation artifacts exceed the approved 50 MiB footprint.")
    report = {"schema_version": 1, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "elapsed_seconds": time.time() - started, "artifact_bytes": footprint_bytes,
              "environment": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ("numpy", "scipy")}},
              "context": {"organism": "Homo sapiens", "reference_cell_line": "U2OS", "model_scope": "single-transcript reporter translation",
                          "qualification": "The cited study fitted U2OS reporters; this run uses an implementation test fixture, not a reconstruction or held-out test of that experiment."},
              "source": {"repository": "MunskyGroup/rSNAPsim", "commit": RSNAP_PIN, "license": "MIT", "assets": provenance},
              "eigen": {key: value for key, value in eigen.items() if key != "file_sha256"},
              "build": build, "sanitized_build": sanitized, "sanitizer": sanitizer_result,
              "protocol": {"seed_values": seeds.tolist(), "replicates_per_scenario": len(seeds), "codons": len(rates),
                           "recording_seconds": [float(times[0]), float(times[-1])], "recorded_points": len(times),
                           "burnin_seconds": 500, "initiation_per_second": 0.03, "termination_per_second": termination, "footprint_codons": 9,
                           "time_units": "seconds", "signal_units": "integer cumulative epitope/probe counts, not protein concentration"},
              "scenarios": scenarios, "reference_fixture_comparison": golden_comparison,
              "controls": {"fixed_seed_reproduced": seed_reproduced, "zero_initiation_absorbing": zero_passed,
                           "single_codon_exact_occupancy": {"expected": expected_occupancy, "observed": short_summary, "within_5_mc_standard_errors": short_passed}},
              "validation_class": "native numerical/stochastic regression and analytic controls; no new experimental predictive validation",
              "limitations": ["One color only; no bursting, leaky probes, FRAP, inhibitor timing or native collision-statistics branches exposed.",
                              "The full-record upstream backend has an off-by-one initialization write and is not used.",
                              "The selected native low-memory backend is unchanged; source flags disable branches with known indexing/initialization issues.",
                              "No initial ribosomes; zero initiation is handled as an exact absorbing state before foreign-function execution.",
                              "No finite cellular ribosome/tRNA/energy pools, mRNA degradation or coupling to SPARCED/metabolism.",
                              "Monte Carlo intervals do not account for parameter uncertainty or transfer between U2OS and MCF10A."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "sanitizer_passed": sanitizer_result["passed"],
                      "fixed_seed_reproduced": seed_reproduced, "single_codon_passed": short_passed,
                      "source_example_mean": scenarios["source_example"]["mean"], "artifact_bytes": footprint_bytes}, indent=2))
    return 0 if seed_reproduced and zero_passed and short_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
