"""Simulate the native signaling and cell-cycle inputs to 72-hour MCF10A growth."""
import argparse
import json
from math import exp, isclose, isfinite, log
from pathlib import Path


def population(low, high, fraction):
    if not all(isfinite(v) for v in (low, high, fraction)) or min(low, high) <= 0:
        raise ValueError("Population endpoints must be positive and the response finite")
    return low * exp(fraction * log(high / low))


def activation(low, observed, high):
    if isclose(low, high, rel_tol=1.e-10, abs_tol=0.):
        raise ValueError("No identifiable native response")
    return (observed - low) / (high - low)


def simulate(ligand, rtol):
    import numpy as np
    from fit_hgf_signal_availability import preparation, trajectory, FIT, HGF_MASS
    from score_flat90_transfer import read_json, sha

    cell, prepared, erk_weights, fingerprint = preparation(rtol, 18)
    calibration = read_json(FIT)
    if fingerprint != calibration["sbml_sha256"]:
        raise ValueError("Native cell differs from the HGF calibration")
    doses = [0., *[40. * 2. ** -i for i in range(9, -1, -1)], 1., 3., 7.5, 15., 30.]
    doses = sorted(set(doses))
    minute = np.arange(0., 72 * 60 + 1., 5.)
    rows = {}
    for dose in doses:
        amount = dose * 1.56 / 10 if ligand == "EGF" else dose * calibration["fraction"] / HGF_MASS
        states = trajectory(cell, prepared, "E" if ligand == "EGF" else "HGF", amount, minute, rtol)
        e2f, rb, rbp, ma = states[[cell.species.index(v) for v in ("E2F", "pRB", "pRBp", "Ma")]]
        gate = e2f * 10. / (10. + rb) * 200. / (200. + rbp)
        observables = {"E2F_gate": gate, "cyclinA_CDK2": ma, "pERK": erk_weights @ states}
        if any(not np.isfinite(v).all() or min(v) < 0 for v in observables.values()):
            raise ValueError("Nonphysical native readout")
        # Use actual hour units for the integral; store a coarser quadrature check.
        rows[str(dose)] = {n: {str(step): float(np.trapezoid(v[::step], minute[::step] / 60))
                               for step in (1, 3)} for n, v in observables.items()}
    return {"ligand": ligand, "native_sbml_sha256": fingerprint, "HGF_availability_sha256": sha(FIT),
            "rtol": rtol, "preparation_hours": 18, "exposure_hours": 72, "areas": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ligand", choices=("EGF", "HGF"))
    cli.add_argument("--rtol", type=float, default=1.e-8)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(simulate(args.ligand, args.rtol), indent=2, allow_nan=False) + "\n")
