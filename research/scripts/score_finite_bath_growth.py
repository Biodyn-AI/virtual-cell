"""Score native steady-state growth proxies and transfer curves from a separate laboratory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


def anchor(values, endpoints):
    """Map a response shape onto the two measured endpoint means."""
    values = np.asarray(values, dtype=float)
    span = values[-1] - values[0]
    if abs(span) <= 1.e-12 or not np.isfinite(values).all():
        raise ValueError("Insufficient finite response range")
    lo, hi = endpoints
    return lo + (hi - lo) * (values - values[0]) / span


def interp_doses(target, doses, values):
    """Interpolate linearly from zero, then on log concentration between positive doses."""
    target, doses, values = (np.asarray(v, dtype=float) for v in (target, doses, values))
    if (len(doses) < 2 or len(doses) != len(values) or doses[0] != 0 or min(target) < 0
            or max(target) > doses[-1] or np.any(np.diff(doses) <= 0)):
        raise ValueError("Dose outside available range or unordered source")
    above = np.log(np.maximum(target, doses[1]))
    return np.where(target < doses[1], values[0] + target / doses[1] * (values[1] - values[0]),
                    np.interp(above, np.log(doses[1:]), values[1:]))


def donor_half_saturation(doses, values):
    scaled = anchor(values, [0, 1])
    doses = np.asarray(doses)

    def loss(log_k):
        shape = anchor(doses / (doses + np.exp(log_k)), [0, 1])
        return np.mean((shape - scaled) ** 2)

    opt = minimize_scalar(loss, bounds=np.log([.0001, 1000]), method="bounded")
    if not opt.success:
        raise RuntimeError(opt.message)
    return float(np.exp(opt.x))


def donor_curve(doses, values, target, fit):
    target = np.asarray(target)
    if fit:
        k = donor_half_saturation(doses, values)
        curve = target / (target + k)
    else:
        curve = interp_doses(target, doses, values)
    return anchor(curve, [0, 1])


def gross_scale_sensitivity(gross):
    comparison = {}
    for ligand, rows in gross["measurements"].items():
        x, y = (np.array([r[k] for r in rows]) for k in ("dose", "count"))
        scaled = anchor(x / (x + np.sqrt(x[1] * x[-1])), [0, 1])
        raw = y[0] + (y[-1] - y[0]) * scaled
        log = np.exp(np.log(y[0]) + np.log(y[-1] / y[0]) * scaled)
        comparison[ligand] = {name: float(np.mean(np.abs(pred[1:-1] - y[1:-1])))
                              for name, pred in (("raw_hill", raw), ("log_hill", log))}
    return comparison


def score_models(doses_pg, observations, root, locks, gross):
    measured = np.asarray(observations)
    doses_pg = np.asarray(doses_pg)
    endpoints = measured[[0,-1]]
    methods = {"linear_dose": anchor(doses_pg, endpoints), "high_response": np.repeat(endpoints[-1], len(measured))}
    # A flat positive-dose model still gets the observed vehicle when one is supplied.
    methods["high_response"][0] = endpoints[0]
    midpoint = np.sqrt(min(doses_pg[doses_pg > 0]) * doses_pg[-1])
    methods["hill_one_midpoint"] = anchor(doses_pg / (doses_pg + midpoint), endpoints)
    donors = gross["measurements"]["EGF"]
    donor_doses = np.array([r["dose"] for r in donors])
    donor_count = np.array([r["count"] for r in donors])
    for scale, values in (("raw", donor_count), ("log", np.log(donor_count))):
        for kind in ("hill", "direct"):
            shape = donor_curve(donor_doses, values, doses_pg / 1000., fit=kind == "hill")
            methods[f"gross_{scale}_{kind}"] = anchor(shape, endpoints)
    for filename, digest in locks.items():
        path = root / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Native forecast has changed: {filename}")
        run = json.loads(path.read_text())
        grid = sorted(map(int, run["rows"]))
        for proxy in run["rows"]["0"]["averages"]:
            vs = [run["rows"][str(pg)]["averages"][proxy] for pg in grid]
            name = f"{proxy}_{run['bath_nL_per_cell']}nL_{run['grade']}"
            methods[name] = anchor(interp_doses(doses_pg, grid, vs), endpoints)
    return {key: {"predicted_percent": values.tolist(),
                  "intermediate_MAE_pp": float(np.mean(abs(values[1:-1] - measured[1:-1])))}
            for key, values in methods.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.results_dir
    spec = json.loads((root / "albeck_prb_observations.json").read_text())
    locks = json.loads((root / "finite_bath_forecast_sha256.json").read_text())
    gross = json.loads((root / "native_growth_dose_scores.json").read_text())
    primary = score_models(spec["doses_pg_ml"], spec["percent_pRb_positive"], root, locks, gross)
    report = {"doses_pg_ml": spec["doses_pg_ml"], "observed_percent": spec["percent_pRb_positive"],
              "comparisons": primary, "gross_response_scale_sensitivity": gross_scale_sensitivity(gross),
              "forecast_sha256": locks}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
