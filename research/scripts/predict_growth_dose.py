"""Estimate steady-state MCF10A pRb positivity from EGF and two measured assay endpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score_finite_bath_growth import anchor, interp_doses

ROOT = Path(__file__).resolve().parents[1]


def predict(folder, dose_pg, top_pg, untreated_percent, top_percent):
    if (not np.isfinite([dose_pg, top_pg, untreated_percent, top_percent]).all()
            or top_pg <= 0 or not 0 <= dose_pg <= top_pg or not 0 <= untreated_percent <= 100
            or not 0 <= top_percent <= 100):
        raise ValueError("Specify an intermediate EGF dose and two measured percentages from 0 to 100")
    path = folder / "finite_bath_growth_50000_tight.json"
    locks = json.loads((folder / "finite_bath_forecast_sha256.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != locks[path.name]:
        raise ValueError("Unexpected underlying kinetic curve")
    rows = json.loads(path.read_text())["rows"]
    grid = sorted(map(int, rows))
    rb = [rows[str(x)]["averages"]["pRBpp_fraction"] for x in grid]
    query, endpoints = [0, dose_pg, top_pg], [untreated_percent, top_percent]
    prediction = anchor(interp_doses(query, grid, rb), endpoints)[1]
    output = {"EGF_pg_ml": dose_pg, "native_RB_percent": float(prediction)}
    donor = json.loads((folder / "albeck_prb_observations.json").read_text())
    if top_pg <= donor["doses_pg_ml"][-1]:
        measured = interp_doses(query, donor["doses_pg_ml"], donor["percent_pRb_positive"])
        output["transferred_Albeck_percent"] = float(anchor(measured, endpoints)[1])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--egf-pg-ml", type=float, required=True)
    parser.add_argument("--top-egf-pg-ml", type=float, required=True)
    parser.add_argument("--untreated-percent", type=float, required=True)
    parser.add_argument("--top-percent", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(predict(ROOT / "results", args.egf_pg_ml, args.top_egf_pg_ml,
                             args.untreated_percent, args.top_percent), indent=2, allow_nan=False))
