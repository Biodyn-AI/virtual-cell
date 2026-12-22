"""Simulate glucose withdrawal using the archived 2023 pancreatic β-cell SBML release."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


MODEL_SHA256 = "77abd13a4d776fc3fd27d6be17e02ebc1e7f2f489799209ed5c5874ac6009f52"
READOUTS = ["IRS_per_vol", "IRS_ss", "IRS_fp", "atp_ratio"]
PROTOCOLS = {"Nashville": (5.6, 16.7, 30), "Vancouver": (3, 15, 50),
             "Tulane": (5.6, 16.7, 30), "reference": (3, 16.8, 60), "no_change": (3, 3, 60)}


def verify_source(source: Path) -> None:
    if hashlib.sha256(source.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("The SBML SHA-256 differs from the designated publication release")


def simulate(source: Path, basal_glucose: float, high_glucose: float, duration: int,
             relative_tolerance: float = 1e-8, absolute_tolerance: float = 1e-11) -> dict:
    """Return original concentrations and secretion readouts before and after the steps."""
    import roadrunner

    engine = roadrunner.RoadRunner(str(source))
    engine.integrator.absolute_tolerance = absolute_tolerance
    engine.integrator.relative_tolerance = relative_tolerance
    # The source contains its own initial equilibration and an upward glucose event at 60 min.
    engine["presim_glc_ext"] = basal_glucose
    engine["sim_glc_ext"] = high_glucose
    engine["[glc_ext]"] = basal_glucose
    selections = ["time", "[glc_ext]", *READOUTS]
    end = 60 + duration
    before = np.asarray(engine.simulate(0, end, 2 * end + 1, selections=selections))
    np.testing.assert_allclose(before[(before[:, 0] > 1) & (before[:, 0] < 59), 1], basal_glucose)
    np.testing.assert_allclose(before[before[:, 0] > 61, 1], high_glucose)

    # Keep the metabolic state at the down-step while replacing only extracellular glucose.
    engine["[glc_ext]"] = basal_glucose
    after = np.asarray(engine.simulate(end, end + 20, 41, selections=selections))
    np.testing.assert_allclose(after[:, 1], basal_glucose)
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("The native solver returned a nonfinite selected readout")
    return {
        "basal": before[118, 2:].tolist(),
        "high": {str(t): before[2 * (end + t), 2:].tolist() for t in (-10, -5, -1, 0)},
        "low": {str(t): after[2 * t, 2:].tolist() for t in (1, 3, 5, 6, 10, 15)},
        "full_time": (np.concatenate((before[:, 0], after[1:, 0])) - 60).tolist(),
        "full_rate": np.concatenate((before[:, 2], after[1:, 2])).tolist(),
        "basal_glucose": basal_glucose, "high_glucose": high_glucose, "duration": duration,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="pancreas_deepa.xml from source release 0.9.6")
    parser.add_argument("output", type=Path, help="new JSON output file")
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-11)
    args = parser.parse_args()
    verify_source(args.model)
    if not all(np.isfinite(tol) and tol > 0 for tol in (args.rtol, args.atol)):
        parser.error("Solver tolerances must be finite and positive")

    import roadrunner

    panels = {site: simulate(args.model, *protocol, args.rtol, args.atol)
              for site, protocol in PROTOCOLS.items()}
    manifest = {"model_sha256": MODEL_SHA256, "version": roadrunner.__version__,
                "columns": READOUTS, "panels": panels, "rtol": args.rtol, "atol": args.atol}
    with args.output.open("x") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
