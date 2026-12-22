#!/usr/bin/env python3
"""Build pinned SPARCED and run bounded numerical and stimulus controls."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from vhcell.signaling import (
    SPARCED_BASE, build_integrated_model, convergence_error, simulate, upstream_test_protocol,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/sparced"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--points", type=int, default=121)
    parser.add_argument("--hgf", type=float, default=0.0, help="Stimulated-condition HGF concentration, nM")
    parser.add_argument("--protocol", choices=["smoke", "upstream_testmodel_72h"], default="smoke")
    args = parser.parse_args()
    if not 0 < args.hours <= 72 or not 2 <= args.points <= 10001 or not math.isfinite(args.hgf) or args.hgf < 0:
        parser.error("Require 0 < hours <= 72, 2 <= points <= 10001, and finite HGF >= 0")
    published = args.protocol == "upstream_testmodel_72h"
    if published and (args.hours != 72 or args.points != 1000 or args.hgf != 0.005):
        parser.error("The verified upstream protocol requires --hours 72 --points 1000 --hgf 0.005")
    args.output = args.output or Path("runs/signaling_72h" if published else "runs/signaling_baseline")
    args.cache = args.cache.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model_path, manifest = build_integrated_model(args.cache)
    if published:
        source_path = args.cache / "jupyter_notebooks/testModel.ipynb"
        protocol = upstream_test_protocol(json.loads(source_path.read_text()))
        protocol.update({"source_url": SPARCED_BASE + "jupyter_notebooks/testModel.ipynb",
                         "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                         "native_backend": "AMICI; not executed in this experiment",
                         "actual_backend": "libRoadRunner CVODE",
                         "model_sha256": manifest["generated_sbml_sha256"]})
        primary, tight = "published_protocol", "published_protocol_tight"
        conditions = [(primary, 1.0, args.hgf, 1e-7), (tight, 1.0, args.hgf, 1e-9)]
    else:
        protocol = {"name": "smoke" if (args.hours, args.points, args.hgf) == (1.0, 121, 0.0) else "custom",
                    "initialization": "Generated integrated SBML default state; only ligand concentrations overridden",
                    "duration_hours": args.hours, "output_points": args.points,
                    "stimulated_egf_nM": 1.0, "stimulated_hgf_nM": args.hgf,
                    "additional_preconditioning": "None"}
        primary, tight = "egf_1nM", "egf_1nM_tight"
        conditions = [("unstimulated", 0.0, 0.0, 1e-7),
                      (primary, 1.0, args.hgf, 1e-7), (tight, 1.0, args.hgf, 1e-9)]
    (args.output / "protocol_manifest.json").write_text(json.dumps(protocol, indent=2) + "\n")
    results = {}
    for name, egf, hgf, tolerance in conditions:
        print(f"Running {name}", flush=True)
        result = simulate(model_path, args.hours * 3600, args.points, egf, tolerance, hgf_nM=hgf)
        import numpy as np
        np.savetxt(args.output / f"{name}.csv", result["selected"], delimiter=",",
                   header=",".join(result["selected_columns"]), comments="")
        np.savez_compressed(args.output / f"{name}.npz", trajectory=result["trajectory"],
                            columns=result["columns"])
        results[name] = result
    error = convergence_error(results[primary]["selected"], results[tight]["selected"])
    columns = results[primary]["selected_columns"]
    marker = results[primary]["selected"][:, columns.index("Mb")]
    summary = {
        "stage": "numerical_reproduction_smoke_test_not_experimental_validation",
        "upstream_commit": manifest["commit"], "model_path": str(model_path),
        "model_sha256": manifest["generated_sbml_sha256"],
        "duration_hours": args.hours, "points": args.points,
        "protocol": protocol,
        "species_count": results[primary]["species_count"],
        "reaction_count": results[primary]["reaction_count"],
        "solver": results[primary]["solver"],
        "declared_units": results[primary]["declared_units"],
        "conditions": {name: {"egf_nM": result["egf_nM"], "hgf_nM": result["hgf_nM"],
                              "relative_tolerance": result["relative_tolerance"],
                              "absolute_tolerance_setting": 1e-12}
                       for name, result in results.items()},
        "audits": {name: result["audit"] for name, result in results.items()},
        "convergence_max_normalized_error": error,
        "convergence_threshold": "0.5% relative + 1e-6 nM absolute on recorded observables",
        "convergence_passed": error <= 1,
        "stimulus_final_differences_nM": (dict(zip(columns[1:],
            (results[primary]["selected"][-1, 1:] - results["unstimulated"]["selected"][-1, 1:]).tolist()))
            if "unstimulated" in results else None),
        "cell_cycle_marker": {"species": "Mb", "unit": "nM", "minimum": float(marker.min()),
                              "maximum": float(marker.max()), "initial": float(marker[0]),
                              "final": float(marker[-1]), "trajectory_file": primary + ".csv",
                              "interpretation": "Cell-cycle signaling marker, not physical division or growth validation"},
        "wall_seconds": time.monotonic() - started,
        "limitations": ["No matching native AMICI trajectory has yet been reproduced",
                        "This does not establish agreement with experimental data",
                        "No metabolic or other cellular module is coupled yet"],
    }
    summary["passed"] = all(r["audit"]["passed"] for r in results.values()) and error <= 1
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
