#!/usr/bin/env python3
"""Compare the faithful C01 Python port with all 100 upstream Maple trajectories."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import scipy

from vhcell.autophagy import (
    AUTOPHAGY_COMMIT, acquire_sources, compare_reference, reference_cases,
    simulate_native,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/autophagy"))
    parser.add_argument("--output", type=Path, default=Path("runs/autophagy_baseline"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    manifest = acquire_sources(args.cache)
    cases, trajectories, parameters = [], [], []
    for name, yap_feedback, catenin_scale, reference in reference_cases(args.cache):
        if reference.shape != (201, 4) or not np.allclose(reference[:, 0], np.arange(201) / 10):
            raise ValueError(f"Unexpected native reference layout: {name}")
        trajectory = simulate_native(yap_feedback, catenin_scale, reference[:, 0])
        tighter = simulate_native(yap_feedback, catenin_scale, reference[:, 0],
                                   rtol=1e-11, atol=1e-14)
        comparison = compare_reference(trajectory, reference)
        convergence = compare_reference(trajectory, tighter, rtol=1e-7, atol=1e-9)
        states = trajectory[:, 1:]
        audit = {
            "finite": bool(np.isfinite(states).all()),
            "nonnegative": bool(np.min(states) >= -1e-9),
            "autophagy_nonincreasing": bool(np.all(np.diff(states[:, 0]) <= 1e-9)),
            "catenin_nondecreasing": bool(np.all(np.diff(states[:, 1]) >= -1e-9)),
            "within_native_capacities": bool(
                np.max(states[:, 0]) <= 1 + 1e-9
                and np.max(states[:, 1]) <= 3 * catenin_scale + 1e-9
                and np.max(states[:, 2]) <= 4 + 1e-9),
        }
        cases.append({"reference_file": name, "v_y": yap_feedback, "v_c": catenin_scale,
                      "initial_A_C_Y": states[0].tolist(), "final_A_C_Y": states[-1].tolist(),
                      "minimum_native_state": float(np.min(states)),
                      "native_comparison": comparison, "convergence": convergence,
                      "audit": audit,
                      "passed": comparison["passed"] and convergence["passed"] and all(audit.values())})
        trajectories.append(trajectory)
        parameters.append([yap_feedback, catenin_scale])
    if len(cases) != 100 or len({tuple(pair) for pair in parameters}) != 100:
        raise ValueError("Expected the complete 10x10 native sweep")

    # v_Y=0 is an analytic limiting control, not a drug or a measured phenotype.
    control_times = np.arange(201) / 10
    zero_feedback = simulate_native(0.0, 0.4, control_times)
    analytic_error = float(np.max(np.abs(zero_feedback[:, 1] - np.exp(-0.1 * control_times))))
    control_passed = analytic_error <= 1e-8 and np.allclose(zero_feedback[:, 2], 0.4, atol=1e-12)
    np.savez_compressed(args.output / "trajectories.npz", trajectories=np.stack(trajectories),
                        parameters_v_y_v_c=np.asarray(parameters),
                        columns=np.array(["native_time", "autophagy", "alpha_catenin", "yap_taz"]))
    np.savetxt(args.output / "zero_feedback_control.csv", zero_feedback, delimiter=",",
               header="native_time,autophagy,alpha_catenin,yap_taz", comments="")
    summary = {
        "stage": "native_numerical_reproduction_not_independent_biological_validation",
        "upstream_commit": AUTOPHAGY_COMMIT, "license": "GPL-3.0",
        "source_manifest": manifest, "solver": "SciPy solve_ivp DOP853",
        "solver_substitution": "SciPy DOP853 replaces Maple dsolve numeric; no native Maple rerun",
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "internal_max_step_native_units": 0.1,
        "state_units": "native unspecified relative/model units; not nM or molecule counts",
        "time_units": "native unspecified; no conversion to hours or seconds established",
        "native_case_count": len(cases), "case_pass_count": sum(case["passed"] for case in cases),
        "native_comparison_tolerance": "2e-5 absolute + 1e-4 relative in native state units",
        "convergence_tolerance": "1e-9 absolute + 1e-7 relative in native state units",
        "max_native_absolute_error": max(case["native_comparison"]["max_absolute_error_native_units"]
                                         for case in cases),
        "analytic_zero_feedback_max_absolute_error": analytic_error,
        "analytic_zero_feedback_passed": bool(control_passed),
        "cases": cases, "wall_seconds": time.monotonic() - started,
        "limitations": [
            "Three phenomenological states; no lysosome, cargo, energy or material conservation model",
            "Native parameter sweep varies rates and initial catenin jointly; it is not a drug dose series",
            "Native YAP starts at 1 for every case despite ambiguous README wording",
            "No independent experimental calibration or validation has been performed here",
            "No SPARCED or metabolic coupling has been introduced",
        ],
    }
    summary["passed"] = bool(control_passed and all(case["passed"] for case in cases))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in {"source_manifest", "cases"}}, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
