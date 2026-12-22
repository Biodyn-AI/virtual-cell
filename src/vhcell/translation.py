"""A bounded, one-color adapter to the unchanged native rSNAPsim SSA.

The supported backend subset excludes upstream bursting, leaky-probe, FRAP and
collision-statistics branches. This module adds no translation reactions.
"""

from __future__ import annotations

import ctypes
import hashlib
from numbers import Real
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import t as student_t

CPP_BRIDGE = r'''
#include <vector>
#include <exception>
#include "ssa_translation_c_w_lowmem.h"

static_assert(sizeof(int) == 4, "The rSNAPsim ABI needs 32-bit int buffers");

extern "C" int vhcell_run_translation(double* rates, int length,
    double* times, int n_times, double initiation, double termination,
    int footprint, int seed, int* probe, int* output, int capacity) {
    if (length < 1 || n_times < 2 || capacity < 3 || footprint < 1 ||
        initiation <= 0 || termination <= 0) return 1;
    try {
        // Disabled native branches still map these buffers, so each pointer
        // remains valid. FRAP storage has the complete dimensions expected
        // by its Eigen map even though FRAP is not enabled.
        std::vector<int> initial(capacity, 0);
        std::vector<int> frap(static_cast<size_t>(n_times) * capacity, 0);
        int flags[3] = {0, 0, 0};
        int watched[1] = {0}, collisions[1] = {0}, collision_x[1] = {0};
        int probe_location[1] = {0}, n_probes[1] = {0};
        double travel_time[1] = {0}, collision_time[1] = {0}, binding[1] = {1};
        translationSSA_lowmem(rates, times, n_times, initiation, termination,
            output, length, 0, 0, 0.0, seed, travel_time, watched, 1,
            n_times, frap.data(), 1, collisions, collision_time, collision_x,
            1, initial.data(), footprint, probe, 1, flags, 1.0, 1.0,
            binding, probe_location, n_probes, capacity);
        return 0;
    } catch (const std::exception&) {
        return 2;
    }
}
'''


def prepare_inputs(rates, times, probe, initiation, termination, footprint, seed) -> dict:
    """Validate finite kinetics and bound every array handed to the native ABI."""
    rates = np.ascontiguousarray(rates, dtype=np.float64)
    times = np.ascontiguousarray(times, dtype=np.float64)
    probe_values = np.asarray(probe, dtype=np.float64)
    if rates.ndim != 1 or len(rates) < 1 or not np.all(np.isfinite(rates)) or np.any(rates <= 0):
        raise ValueError("Codon rates must be a nonempty, finite, positive vector.")
    if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Recording times must be finite, nonnegative and strictly increasing.")
    if probe_values.shape != rates.shape or not np.all(np.isfinite(probe_values)):
        raise ValueError("One finite cumulative probe value is needed per codon.")
    if np.any(probe_values < 0) or np.any(probe_values != np.rint(probe_values)) or np.any(np.diff(probe_values) < 0):
        raise ValueError("The supported probe is a nonnegative cumulative integer vector.")
    if not isinstance(initiation, Real) or not isinstance(termination, Real):
        raise ValueError("Kinetic rates must be real scalar 64-bit representable values.")
    native_initiation, native_termination = float(initiation), float(termination)
    if (not np.isfinite(native_initiation) or native_initiation < 0
            or (initiation != 0 and native_initiation == 0)
            or not np.isfinite(native_termination) or native_termination <= 0):
        raise ValueError("Initiation must be finite/nonnegative and termination positive in native 64-bit precision, without underflow.")
    if (not isinstance(footprint, (int, np.integer)) or footprint < 1
            or footprint > np.iinfo(np.int32).max):
        raise ValueError("Footprint must be a positive signed 32-bit integer number of codons.")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed <= np.iinfo(np.int32).max:
        raise ValueError("The native seed must fit a nonnegative signed 32-bit integer.")
    # A hop allowed at pre-step gap >R can leave gap R, and initiation at
    # position1 also permits gap R. Thus the post-event packing maximum is
    # ceil(N/R), plus two spare slots including the required empty sentinel.
    capacity = (len(rates) - 1) // int(footprint) + 3
    if int(np.max(probe_values)) * capacity > np.iinfo(np.int32).max:
        raise ValueError("Probe-weighted occupancy would overflow the native int32 output.")
    workspace_bytes = 4 * (len(rates) * capacity + len(times) * capacity + capacity**2 + len(times) + 10 * capacity)
    if workspace_bytes > 16 * 1024 * 1024:
        raise ValueError("The native workspace would exceed this adapter's 16 MiB bound.")
    return {"rates": rates, "times": times,
            "probe": np.ascontiguousarray(probe_values, dtype=np.int32),
            "ribosome_capacity": capacity, "estimated_native_workspace_bytes": workspace_bytes}


def compile_backend(source_dir: Path, eigen_parent: Path, build_dir: Path, *, sanitized=False) -> dict:
    """Compile the upstream engine plus an ABI bridge; preserve the engine source."""
    build_dir.mkdir(parents=True, exist_ok=True)
    bridge = build_dir / "bridge.cpp"
    bridge.write_text(CPP_BRIDGE)
    library = build_dir / ("librsnap_asan.so" if sanitized else "librsnap.so")
    flags = ["-std=c++11", "-fPIC", "-shared", "-DEIGEN_MPL2_ONLY"]
    flags += (["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if sanitized else ["-O2"])
    command = ["g++", *flags, "-I", str(eigen_parent), "-I", str(source_dir),
               str(source_dir / "ssa_translation_c_w_lowmem.cpp"), str(bridge), "-o", str(library)]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if completed.returncode:
        raise RuntimeError(f"Native backend compilation failed:\n{completed.stderr}")
    version = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    return {"library": str(library.resolve()), "compiler": version, "command": command,
            "compiler_stderr": completed.stderr, "bridge_sha256": hashlib.sha256(CPP_BRIDGE.encode()).hexdigest(),
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "sanitized": sanitized, "native_source_modified": False}


def simulate_trajectory(library_path, rates, times, probe, *, initiation=0.03,
                        termination=10.0, footprint=9, seed=0) -> np.ndarray:
    """Simulate one empty-initial-state trace in native integer probe-count units."""
    inputs = prepare_inputs(rates, times, probe, initiation, termination, footprint, seed)
    output = np.zeros(len(inputs["times"]), dtype=np.int32)
    # With no initial ribosomes and zero initiation, no event can occur. Avoid
    # passing this absorbing state to the upstream division by total propensity.
    if initiation == 0:
        return output
    library = ctypes.CDLL(str(library_path))
    run = library.vhcell_run_translation
    double_pointer = ctypes.POINTER(ctypes.c_double)
    int_pointer = ctypes.POINTER(ctypes.c_int32)
    run.argtypes = [double_pointer, ctypes.c_int, double_pointer, ctypes.c_int,
                    ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                    int_pointer, int_pointer, ctypes.c_int]
    run.restype = ctypes.c_int
    code = run(inputs["rates"].ctypes.data_as(double_pointer), len(inputs["rates"]),
               inputs["times"].ctypes.data_as(double_pointer), len(inputs["times"]),
               float(initiation), float(termination), int(footprint), int(seed),
               inputs["probe"].ctypes.data_as(int_pointer), output.ctypes.data_as(int_pointer),
               inputs["ribosome_capacity"])
    if code:
        raise RuntimeError(f"Native rSNAPsim bridge returned error {code}.")
    if np.any(output < 0) or np.any(output > inputs["ribosome_capacity"] * int(inputs["probe"][-1])):
        raise RuntimeError("Native output violated the probe-weighted occupancy bound.")
    return output


def summarize_ensemble(traces, *, burnin_index: int) -> dict:
    """Quantify Monte Carlo uncertainty across independent trajectory summaries."""
    traces = np.asarray(traces)
    if traces.ndim != 2 or traces.shape[0] < 2 or not 0 <= burnin_index < traces.shape[1]:
        raise ValueError("Need at least two traces and a valid burn-in index.")
    if not np.all(np.isfinite(traces)):
        raise ValueError("Trajectory summaries require finite observations.")
    kept = traces[:, burnin_index:]
    means = kept.mean(axis=1)
    variances = kept.var(axis=1)
    mean = float(means.mean())
    standard_error = float(means.std(ddof=1) / np.sqrt(len(means)))
    half_width = float(student_t.ppf(0.975, len(means) - 1) * standard_error)
    return {"replicates": len(means), "samples_per_trace_after_burnin": kept.shape[1],
            "mean": mean, "mean_standard_error": standard_error,
            "mean_95_percent_mc_interval": [mean - half_width, mean + half_width],
            "mean_within_trace_variance": float(variances.mean()),
            "variance_standard_error": float(variances.std(ddof=1) / np.sqrt(len(variances))),
            "trajectory_means": means.tolist(),
            "uncertainty_scope": "Monte Carlo uncertainty across independent simulated traces; excludes kinetic-parameter and biological uncertainty."}
