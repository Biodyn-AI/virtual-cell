"""Observation-only completion counts on a separately hashed native SSA clone.

The original rSNAPsim source, propensities, random draws, and state updates stay
unchanged. Counts describe released full-length chains in the native model;
they do not assert folding, maturation, or functional protein concentration.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from vhcell.translation import CPP_BRIDGE, prepare_inputs


RSNAP_PIN = "af3e496d5252e1d2e1da061277123233a5d609b4"
PINNED_ASSETS = {
    "ssa_translation_c_w_lowmem.cpp": {
        "bytes": 11076, "git_blob_sha1": "0ccde659d15239d94ba03d2073cd977aacb88ce5",
        "sha256": "e4e2080c4fc8a15bc7dcf686ce96fc257b65d2277117f211fd0d31d56c1c4ffd"},
    "ssa_translation_c_w_lowmem.h": {
        "bytes": 477, "git_blob_sha1": "19fedf220670f2d6e2cef421092c05abba433d37",
        "sha256": "3a707444754d56398d4841321950e8a9be5d232c0879419619763230df4ed18f"},
}


def _replace_once(content: bytes, old: bytes, new: bytes, label: str) -> bytes:
    if content.count(old) != 1:
        raise ValueError(f"Expected exactly one instrumentation site: {label}")
    return content.replace(old, new, 1)


def instrument_texts(cpp: bytes, header: bytes) -> tuple[dict[str, bytes], dict]:
    """Verify exact source identities, then insert auditable observation code."""
    originals = {"ssa_translation_c_w_lowmem.cpp": cpp, "ssa_translation_c_w_lowmem.h": header}
    for name, content in originals.items():
        expected = PINNED_ASSETS[name]
        blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if (len(content) != expected["bytes"] or blob != expected["git_blob_sha1"]
                or hashlib.sha256(content).hexdigest() != expected["sha256"]):
            raise ValueError(f"Input is not the exact pinned native asset: {name}")
    cpp_name, header_name = "ssa_translation_c_w_lowmem.cpp", "ssa_translation_c_w_lowmem.h"
    specifications = [
        (cpp_name, b"#include <iostream>", b'#include "ssa_translation_c_w_lowmem.h"\n#include <iostream>', "shared_checked_counter_header"),
        (header_name, b"extern void translationSSA_lowmem",
         b"#include <cstdint>\n#include <limits>\n#include <stdexcept>\n"
         b"inline void vhcell_checked_increment(std::int64_t& count) {\n"
         b"    if (count == std::numeric_limits<std::int64_t>::max())\n"
         b"        throw std::overflow_error(\"Completion count exceeds int64\");\n"
         b"    ++count;\n}\nextern void translationSSA_lowmem", "header_checked_counter"),
        (cpp_name, b"int rib_max)", b"int rib_max, std::int64_t* completion_output)", "source_observer_argument"),
        (header_name, b"int rib_max)", b"int rib_max, std::int64_t* completion_output)", "header_observer_argument"),
        (cpp_name, b"int ind = 0;", b"int ind = 0;\n    std::int64_t completed_count = 0;", "counter_initialization"),
        (cpp_name, b"            it+=1;", b"            completion_output[it] = completed_count;\n            it+=1;", "pre_event_observation"),
        (cpp_name, b"\t\tif (bursting){\n\t\t\tif (ind == NR+2){",
         b"        // Observation only: the selected event releases the full-length leading chain.\n"
         b"        if (ind == 1 && NR > 0 && X(0,0) == N && t <= tf) {\n"
         b"            vhcell_checked_increment(completed_count);\n        }\n\n"
         b"\t\tif (bursting){\n\t\t\tif (ind == NR+2){", "selected_in_horizon_termination"),
        (cpp_name, b"\tif (stats){\n\t\tn_ribs(0) = number_ribs;",
         b"    // Observer-only final fill handles an event exactly at the final sample.\n"
         b"    // Native probe recording and every SSA state update remain untouched.\n"
         b"    while (it < Nt) {\n        completion_output[it] = completed_count;\n        it += 1;\n    }\n"
         b"\tif (stats){\n\t\tn_ribs(0) = number_ribs;", "equal_final_time_observation"),
    ]
    transformed = dict(originals)
    insertions = []
    for name, old, new, label in specifications:
        transformed[name] = _replace_once(transformed[name], old, new, label)
        insertions.append({"file": name, "label": label, "expected_match_count": 1,
                           "old": old.decode(), "new": new.decode()})
    for name, content in transformed.items():
        restored = content
        for insertion in reversed([entry for entry in insertions if entry["file"] == name]):
            restored = _replace_once(restored, insertion["new"].encode(), insertion["old"].encode(), "reverse_" + insertion["label"])
        if restored != originals[name]:
            raise ValueError("Unapproved native source alteration outside observer insertions")
    manifest = {
        "variant": "rsnapsim_completion_observer_v1", "repository": "MunskyGroup/rSNAPsim",
        "commit": RSNAP_PIN, "license": "MIT", "original_assets": PINNED_ASSETS,
        "insertions": insertions, "all_other_source_bytes_unchanged": True,
        "instrumented_assets": {name: {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
                                for name, content in transformed.items()},
        "semantics": "Cumulative full-length release count, right-continuous at requested samples; no beyond-horizon event counted",
        "disabled_features_preserved": ["bursting", "leaky probes", "FRAP", "collision statistics"],
    }
    return transformed, manifest


def prepare_observer_sources(native_dir: Path, destination: Path) -> dict:
    originals = {name: (native_dir / name).read_bytes() for name in PINNED_ASSETS}
    transformed, manifest = instrument_texts(originals["ssa_translation_c_w_lowmem.cpp"],
                                              originals["ssa_translation_c_w_lowmem.h"])
    notice = (native_dir / "LICENCE.txt").read_bytes()
    if (len(notice) != 1090 or hashlib.sha1(f"blob {len(notice)}\0".encode() + notice).hexdigest()
            != "37e5d3541267cacc8dded33358d34c421b91cc47"):
        raise ValueError("The pinned MIT license notice is required with the source variant")
    destination.mkdir(parents=True, exist_ok=False)
    for name, content in transformed.items():
        with (destination / name).open("xb") as output:
            output.write(content)
    with (destination / "LICENCE.txt").open("xb") as output:
        output.write(notice)
    manifest["license_notice_sha256"] = hashlib.sha256(notice).hexdigest()
    manifest["native_source_directory"] = str(native_dir.resolve())
    manifest["observer_module_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (destination / "observer_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _observer_bridge() -> str:
    bridge = CPP_BRIDGE
    changes = [
        ("vhcell_run_translation(", "vhcell_run_translation_completions("),
        ("int* probe, int* output, int capacity)", "int* probe, int* output, int capacity, std::int64_t* completion_output)"),
        ("n_probes, capacity);", "n_probes, capacity, completion_output);"),
    ]
    for old, new in changes:
        if bridge.count(old) != 1:
            raise ValueError("Original bridge ABI changed; observer extension requires a new audit")
        bridge = bridge.replace(old, new, 1)
    # The fixture has its own RNG. It never runs inside the SSA or advances its
    # RNG; it reproduces the first initiation/termination times on one codon.
    return bridge + r'''
#include <cstdint>
#include <random>
#include <cmath>
static_assert(sizeof(std::int64_t) == 8, "Completion ABI requires int64");
extern "C" int vhcell_test_checked_increment(std::int64_t initial, std::int64_t* output) {
    *output = initial;
    try {
        vhcell_checked_increment(*output);
        return 0;
    } catch (const std::exception&) {
        return 2;
    }
}
extern "C" double vhcell_first_completion_time(double initiation, double termination, int seed) {
    std::mt19937_64 rng;
    rng.seed(seed);
    std::uniform_real_distribution<double> unif(0, 1);
    double t = 0;
    for (double rate : {initiation, termination}) {
        double r1 = unif(rng);
        double r2 = unif(rng);
        (void)r2;
        if (r1 == 0) r1 = unif(rng);
        t -= std::log(r1) / rate;
    }
    return t;
}
'''


def compile_observer(source_dir: Path, eigen_parent: Path, build_dir: Path, *, sanitized=False) -> dict:
    build_dir.mkdir(parents=True, exist_ok=True)
    bridge = build_dir / "completion_bridge.cpp"
    bridge_text = _observer_bridge()
    with bridge.open("x") as output:
        output.write(bridge_text)
    library = build_dir / ("libcompletions_asan.so" if sanitized else "libcompletions.so")
    flags = ["-std=c++11", "-fPIC", "-shared", "-DEIGEN_MPL2_ONLY"]
    flags += (["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if sanitized else ["-O2"])
    command = ["g++", *flags, "-I", str(eigen_parent), "-I", str(source_dir),
               str(source_dir / "ssa_translation_c_w_lowmem.cpp"), str(bridge), "-o", str(library)]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if completed.returncode:
        raise RuntimeError("Observer compilation failed:\n" + completed.stderr)
    return {"library": str(library.resolve()), "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "bridge_sha256": hashlib.sha256(bridge_text.encode()).hexdigest(), "command": command,
            "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
            "compiler_stderr": completed.stderr, "sanitized": sanitized}


def simulate_completions(library_path, rates, times, probe, *, initiation=0.03,
                         termination=10.0, footprint=9, seed=0) -> dict:
    inputs = prepare_inputs(rates, times, probe, initiation, termination, footprint, seed)
    if inputs["estimated_native_workspace_bytes"] + 8 * len(inputs["times"]) > 16 * 1024 ** 2:
        raise ValueError("Combined observer/native workspace would exceed16MiB")
    output = np.zeros(len(inputs["times"]), dtype=np.int32)
    completions = np.zeros(len(inputs["times"]), dtype=np.int64)
    if initiation != 0:
        library = ctypes.CDLL(str(library_path))
        run = library.vhcell_run_translation_completions
        doubles, ints, int64s = (ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64))
        run.argtypes = [doubles, ctypes.c_int, doubles, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                        ctypes.c_int, ctypes.c_int, ints, ints, ctypes.c_int, int64s]
        run.restype = ctypes.c_int
        code = run(inputs["rates"].ctypes.data_as(doubles), len(inputs["rates"]),
                   inputs["times"].ctypes.data_as(doubles), len(inputs["times"]),
                   float(initiation), float(termination), int(footprint), int(seed),
                   inputs["probe"].ctypes.data_as(ints), output.ctypes.data_as(ints), inputs["ribosome_capacity"],
                   completions.ctypes.data_as(int64s))
        if code:
            raise RuntimeError(f"Native observer bridge returned error {code}")
    if np.any(output < 0) or np.any(output > inputs["ribosome_capacity"] * int(inputs["probe"][-1])):
        raise RuntimeError("Observer probe output violated the native occupancy bound")
    if completions[0] != 0 or np.any(completions < 0) or np.any(np.diff(completions) < 0):
        raise RuntimeError("Completion counts must start at zero and remain monotone nonnegative integers")
    return {"probe_counts": output, "completed_chain_counts": completions,
            "time_origin_seconds": float(inputs["times"][0]),
            "count_units": "released full-length model chains per transcript; not fluorescence or functional protein concentration"}


def first_completion_time(library_path, *, initiation: float, termination: float, seed: int) -> float:
    prepare_inputs([5], [0, 1], [1], initiation, termination, 9, seed)
    if initiation <= 0:
        raise ValueError("The first-completion fixture requires positive initiation")
    library = ctypes.CDLL(str(library_path))
    fixture = library.vhcell_first_completion_time
    fixture.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int]
    fixture.restype = ctypes.c_double
    return float(fixture(initiation, termination, seed))


def expected_completion_mean(elapsed_times, *, initiation: float, termination: float) -> np.ndarray:
    times = np.asarray(elapsed_times, dtype=float)
    if (not np.all(np.isfinite(times)) or np.any(times < 0) or not np.isfinite(initiation)
            or initiation < 0 or not np.isfinite(termination) or termination <= 0):
        raise ValueError("Finite nonnegative elapsed times/initiation and positive termination are required")
    if initiation == 0:
        return np.zeros_like(times)
    rate_sum = initiation + termination
    x = rate_sum * times
    if not np.isfinite(rate_sum) or not np.all(np.isfinite(x)):
        raise ValueError("One-codon expected-count arithmetic overflow")
    # x+expm1(-x) loses its positive quadratic term near zero; a short Taylor
    # expansion preserves the initially empty two-state process without clipping.
    small = x < 1e-3
    integrated = np.empty_like(x)
    integrated[small] = x[small] ** 2 * (0.5 - x[small] / 6 + x[small] ** 2 / 24 - x[small] ** 3 / 120 + x[small] ** 4 / 720)
    integrated[~small] = x[~small] + np.expm1(-x[~small])
    return (initiation / rate_sum) * (termination / rate_sum) * integrated
