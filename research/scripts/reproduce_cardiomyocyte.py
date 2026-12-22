#!/usr/bin/env python3
"""Pin, audit, generate and reproduce the supplied T-World CellML baseline."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.cardiomyocyte import NativeModel, normalize_connections, state_convergence

PIN = "aefb01258d666b0a6b4345517d0f2bb3ccc91fc0"
ASSETS = {
    "CellML/TWorld.cellml": (522461, "be42c38abdd31dbd3aeac0271ad8c59589a936507084db0d0822af9ccad1a282"),
    "LICENSE": (1073, "3423c8243fefa2c36eca22c87086dd0f4d1496cfc8c7214985f8ead544f6205d"),
    "README.md": (5096, "694324b4ea40560483def3beab1af6bb277135f42598b413f68d2cfca9766514"),
    "sampleScript_01_basicPacing.m": (960, "6d8413a8c513bfce9966139f14f3f98fb67b14ede0cfbb383653715ff2fa0980"),
    "getDefaultParameters.m": (3585, "76a79a9344b0becf0c67988792bb4bea3c4255c878519568cb82276c08f7d7d5"),
    "getStartingState.m": (12356, "fdb3d16601df01db7d505e24f05d74505377a2b02052211cdce1459b68c82c20"),
    "modelRunner.m": (8857, "de058ac70c4ba7bf9feb868e4a1a0af71a0f14895dc42c6d5a560e29b61bb087"),
    "DataReporter.m": (11395, "0ae7718e2cc2a95838ec34588ba565ea8f3a200a5da5fc521e818b81e5827eb4"),
}


def describe_file(path: Path) -> dict:
    content = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest()}


def acquire_assets(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for relative, (size, digest) in ASSETS.items():
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/jtmff/TWorld/{PIN}/{relative}"
        if not target.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read(size + 1)
            if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Pinned source download failed verification: {relative}")
            target.write_bytes(content)
        info = describe_file(target)
        if info["bytes"] != size or info["sha256"] != digest:
            raise ValueError(f"Cached source failed verification: {relative}")
        manifest[relative] = {**info, "url": url}
    return manifest


def logged_issues(logger) -> list[dict]:
    return [{"level": int(logger.issue(i).level()), "description": logger.issue(i).description()}
            for i in range(logger.issueCount())]


def generate_backend(directory: Path) -> dict:
    import libcellml
    if libcellml.versionString() != "0.7.2":
        raise ValueError("Reproduction requires the pinned libCellML 0.7.2 generator.")
    original = (directory / "CellML/TWorld.cellml").read_text()
    normalized, normalization = normalize_connections(original)
    if normalization["merged_connection_elements"] != 1:
        raise ValueError("The pinned source should require exactly one structural merge.")
    derived = directory / "TWorld.normalized.cellml"
    derived.write_text(normalized)
    parser = libcellml.Parser(False)  # Official legacy CellML 1.0→2.0 parsing.
    model = parser.parseModel(normalized)
    validator = libcellml.Validator()
    validator.validateModel(model)
    analyser = libcellml.Analyser()
    analyser.analyseModel(model)
    diagnostics = {name: {"errors": logger.errorCount(), "warnings": logger.warningCount(),
                          "issues": logged_issues(logger)}
                   for name, logger in [("parser", parser), ("validator", validator), ("analyser", analyser)]}
    if any(item["errors"] for item in diagnostics.values()):
        raise ValueError(f"CellML is not executable without unresolved errors: {diagnostics}")
    analysed = analyser.analyserModel()
    if not analysed.isValid() or analysed.typeAsString(analysed.type()) != "ode" or analysed.hasExternalVariables():
        raise ValueError("The native model is not a complete explicit ODE.")
    if analysed.stateCount() != 93:
        raise ValueError("Unexpected native differential-state count.")
    metadata = {}
    for key, count_method, value_method in [
            ("states", "stateCount", "state"), ("constants", "constantCount", "constant"),
            ("computed_constants", "computedConstantCount", "computedConstant"),
            ("algebraic_variables", "algebraicVariableCount", "algebraicVariable")]:
        metadata[key] = []
        for i in range(getattr(analysed, count_method)()):
            item = getattr(analysed, value_method)(i)
            if item.index() != i:
                raise ValueError("Generated metadata index is inconsistent.")
            variable = item.variable()
            metadata[key].append({"name": variable.name(), "units": variable.units().name(),
                                  "component": variable.parent().name()})
    voi = analysed.voi().variable()
    metadata["voi"] = {"name": voi.name(), "units": voi.units().name(), "component": voi.parent().name()}
    if metadata["voi"]["units"] != "millisecond":
        raise ValueError("Unexpected independent-variable annotation.")
    generator = libcellml.Generator()
    header, implementation = directory / "model.h", directory / "model.c"
    header.write_text(generator.interfaceCode(analysed))
    implementation.write_text(generator.implementationCode(analysed))
    metadata_path = directory / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    library = directory / "libtworld.so"
    command = ["gcc", "-std=c99", "-O2", "-fPIC", "-shared", str(implementation), "-o", str(library), "-lm"]
    completed = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    model_adapter = NativeModel(library, metadata_path)
    initial_differences = []
    for i in range(analysed.stateCount()):
        source_initial = float(analysed.state(i).initialisingVariable().initialValue())
        initial_differences.append(abs(source_initial - model_adapter.initial_states[i]))
    if max(initial_differences) != 0:
        raise ValueError("Generated initial states differ from source initial values.")
    return {"normalization": normalization, "normalized_source": describe_file(derived),
            "diagnostics": diagnostics, "counts": {key: len(metadata[key]) for key in ["states", "constants", "computed_constants", "algebraic_variables"]},
            "voi": metadata["voi"], "generated_files": [describe_file(path) for path in [header, implementation, metadata_path, library]],
            "compiler_command": command, "compiler_version": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
            "compiler_stderr": completed.stderr, "source_initial_values_max_abs_difference": max(initial_differences)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/cardiomyocyte"))
    parser.add_argument("--output", type=Path, default=Path("results/cardiomyocyte_baseline.json"))
    parser.add_argument("--beats", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args()
    started = time.perf_counter()
    project = Path(__file__).resolve().parents[1]
    project_bytes_before = sum(path.stat().st_size for path in project.rglob("*") if path.is_file())
    if project_bytes_before > 1024 ** 3:
        raise RuntimeError("The shared project already exceeds its 1 GiB guard.")
    if shutil.disk_usage(args.artifacts.resolve().parent).free < 1024 ** 3:
        raise RuntimeError("Preserve at least 1 GiB of free disk before this bounded run.")
    assets = acquire_assets(args.artifacts)
    backend = generate_backend(args.artifacts)
    model = NativeModel(args.artifacts / "libtworld.so", args.artifacts / "metadata.json")
    source_defaults = {f"{entry['component']}.{entry['name']}": float(model.arrays["constants"][i])
                       for i, entry in enumerate(model.metadata["constants"])
                       if entry["component"] in {"environment", "multipliers", "PKA"}}
    if source_defaults.get("environment.celltype") != 0 or source_defaults.get("environment.sex") != 0:
        raise ValueError("Pinned baseline must retain its native endocardial/sex-neutral defaults.")
    period = model.constant("i_Stim_Period", "millisecond")
    amplitude = model.constant("i_Stim_Amplitude", "microA_per_microF")
    protocol = {name: model.constant(name, units) for name, units in [
        ("i_Stim_Start", "millisecond"), ("i_Stim_Period", "millisecond"),
        ("i_Stim_PulseDuration", "millisecond"), ("i_Stim_Amplitude", "microA_per_microF")]}
    stimulus = [{"time_ms": t, "native_stimulus_microA_per_microF": float(model.evaluate(t, model.initial_states)[1][3])}
                for t in [0, 0.5, 1, 1.1, period - 0.1, period, period + 0.5]]
    stimulus_pass = [item["native_stimulus_microA_per_microF"] for item in stimulus] == [amplitude, amplitude, amplitude, 0, 0, amplitude, amplitude]
    primary = model.simulate(args.beats)
    tighter = model.simulate(args.beats, rtol=2e-8, atol=2e-10)
    if not np.array_equal(primary["times_ms"], tighter["times_ms"]):
        raise ValueError("Convergence comparison requires identical recording grids.")
    full_state_audit = state_convergence(primary["states"], tighter["states"], model.metadata["states"])
    difference = np.max(np.abs(primary["observations"][:, :3] - tighter["observations"][:, :3]), axis=0)
    # These are numerical convergence gates, not ranges fitted to physiology.
    convergence = {"max_abs_voltage_difference_mV": float(difference[0]),
                   "max_abs_cai_difference_nM": float(difference[1] * 1e6),
                   "max_abs_tension_difference_kPa": float(difference[2]),
                   "thresholds": {"voltage_mV": 0.2, "cai_nM": 0.5, "tension_kPa": 0.05},
                   "passed": bool(np.all(difference <= np.array([0.2, 0.5e-6, 0.05])))}
    native_checks = {"native_stimulus_matches_embedded_protocol": stimulus_pass,
                     "all_states_and_observations_finite": bool(np.all(np.isfinite(primary["states"])) and np.all(np.isfinite(primary["observations"]))),
                     "every_beat_has_completed_apd90": all(item["apd90_ms_native_reporter"] is not None for item in primary["beat_features"]),
                     "every_beat_has_positive_cai": bool(np.min(primary["observations"][:, 1]) > 0),
                     "every_beat_has_active_tension_transient": all(item["peak_active_tension_kPa"] > item["end_active_tension_kPa"] for item in primary["beat_features"])}
    report = {
        "schema_version": 1, "module": "human_ventricular_cardiomyocyte", "upstream": {"repository": "https://github.com/jtmff/TWorld", "commit": PIN, "license": "MIT", "paper_doi": "10.1161/CIRCRESAHA.125.328073"},
        "context": {"cell_type": "human ventricular endocardial cardiomyocyte", "source_celltype": 0, "source_sex": 0,
                    "independent_of_other_cell_contexts": True, "cellml_implementation_date_in_source": "2025-06-18",
                    "scope": "Native CellML numerical baseline; no independent held-out biological prediction or drug protocol."},
        "assets": assets, "backend": backend, "source_defaults": source_defaults,
        "native_protocol": protocol, "stimulus_checks": stimulus,
        "initial_readouts": dict(zip(["voltage_mV", "cai_mM", "active_tension_kPa", "stimulus_microA_per_microF"], model.evaluate(0, model.initial_states)[1].tolist())),
        "primary": {key: primary[key] for key in ["beat_features", "solver", "solver_segments"]},
        "tighter": {key: tighter[key] for key in ["beat_features", "solver", "solver_segments"]},
        "numerical_convergence": convergence, "full_state_convergence": full_state_audit,
        "native_checks": native_checks,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {name: importlib.metadata.version(name) for name in ["libcellml", "numpy", "scipy"]}},
        "reproduction": {"argv": sys.argv, "working_directory": str(Path.cwd()),
                         "project_bytes_before": project_bytes_before},
        "runtime_seconds": time.perf_counter() - started,
        "interpretation": "The upstream unit annotations trigger dimensional warnings. Coordinate labels are retained; this is not a dimensional-consistency certification. Numerical pacing reproduction is not independent experimental validation.",
    }
    trajectory = args.artifacts / "baseline_trace.npz"
    np.savez_compressed(trajectory, times_ms=primary["times_ms"], voltage_mV=primary["observations"][:, 0],
                        cai_mM=primary["observations"][:, 1], tension_kPa=primary["observations"][:, 2])
    report["trajectory"] = describe_file(trajectory)
    report["artifact_bytes"] = sum(path.stat().st_size for path in args.artifacts.rglob("*") if path.is_file())
    if report["artifact_bytes"] > 25 * 1024 ** 2:
        raise RuntimeError("Cardiomyocyte artifact budget exceeded.")
    report["passed"] = bool(all(native_checks.values()) and convergence["passed"] and full_state_audit["passed"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "beats": primary["beat_features"], "convergence": convergence,
                      "artifact_bytes": report["artifact_bytes"], "output": str(args.output)}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
