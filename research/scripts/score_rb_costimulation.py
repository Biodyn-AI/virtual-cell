"""Transfer pRb dose and co-stimulation predictions into the 24-hour Worster assay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score_finite_bath_growth import anchor, donor_curve, interp_doses
from simulate_rb_costimulation import shared_scale


def assess(curves, doses, measured):
    reference = np.asarray(measured["none"])
    summary = {}
    for method, arms in curves.items():
        errors, conditional = {}, {}
        for arm, pred in arms.items():
            truth = np.asarray(measured[arm])
            index = slice(1, -1) if arm == "none" else slice(None)
            errors[arm] = float(np.mean(np.abs(pred[index] - truth[index])))
            if arm != "none":
                # Give every method the measured EGF-alone value at the matched dose.
                contrast = pred - arms["none"]
                conditional[arm] = float(np.mean(abs(reference + contrast - truth)))
        summary[method] = {"predicted_percent": {k: v.tolist() for k, v in arms.items()},
                           "MAE_pp": errors, "conditional_combination_MAE_pp": conditional,
                           "equal_combination_MAE_pp": float(np.mean([errors["insulin"], errors["IGF1"]]))}
    return {"doses_pg_ml": doses.tolist(), "measured_percent": measured, "methods": summary}


def score(root):
    obs = json.loads((root / "worster_prb_observations.json").read_text())
    x = np.array(obs["doses_pg_ml"])
    measured = obs["percent_pRb_positive"]
    endpoints = np.array(measured["none"])[[0, -1]]
    arms = ("none", "insulin", "IGF1")
    computed = {}
    for filename, digest in json.loads((root / "rb_costimulation_forecast_sha256.json").read_text()).items():
        raw = (root / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("24-hour native forecast changed")
        run = json.loads(raw)
        doses = sorted(map(int, run["rows"]))
        for proxy in ("endpoint", "average"):
            native = [run["rows"][str(d)][proxy] for d in doses]
            name = f"native_{run['preparation_hours']}h_{proxy}"
            computed.setdefault(name, {})[run["second_ligand"]] = interp_doses(x, doses, native)
    curves = {}
    for name, predictions in computed.items():
        curves[name] = {arm: shared_scale(values, predictions["none"][[0,-1]], endpoints)
                        for arm, values in predictions.items()}
    albeck = json.loads((root / "albeck_prb_observations.json").read_text())
    kinetic = json.loads((root / "finite_bath_growth_50000_tight.json").read_text())
    grid = sorted(map(int, kinetic["rows"]))
    donor_native = [kinetic["rows"][str(d)]["averages"]["pRBpp_fraction"] for d in grid]
    curves1 = {"native_steady_RB": anchor(interp_doses(x, grid, donor_native), endpoints),
               "midpoint_hill": anchor(x / (x + np.sqrt(x[1] * x[-1])), endpoints),
               "linear": anchor(x, endpoints), "constant_max": np.repeat(float(endpoints[-1]), len(x))}
    curves1["constant_max"][0] = endpoints[0]
    for fit in (False, True):
        # Use ng/mL to retain the same broad EC50 bounds as the Gross comparison.
        scaled = donor_curve(np.array(albeck["doses_pg_ml"]) / 1000, albeck["percent_pRb_positive"], x / 1000, fit)
        curves1["albeck_hill" if fit else "albeck_direct"] = anchor(scaled, endpoints)
    for name, single_arm in curves1.items():
        curves[name] = {arm: single_arm.copy() for arm in arms}
    return assess(curves, x, measured)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(score(args.root), indent=2, allow_nan=False) + "\n")
