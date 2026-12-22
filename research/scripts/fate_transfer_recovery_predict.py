"""Forecast cell numbers after zinc restoration using an independently measured control curve."""
import argparse
import json

import numpy as np

from fate_transfer_resupply import DELAYS


def forecast_count(anchor, hours, reference_hours, reference_counts):
    times, counts = np.asarray(reference_hours,dtype=float), np.asarray(reference_counts,dtype=float)
    if (not np.isfinite([anchor,hours]).all() or anchor <= 0 or hours < 0 or times.ndim != 1
            or times.shape != counts.shape or not len(times) or not np.isfinite(times).all()
            or not np.isfinite(counts).all() or np.any(counts <= 0) or times[0] != 0 or np.any(np.diff(times)<=0)):
        raise ValueError("Supply a positive switch count and positive control observations on increasing hours from zero")
    productive = max(0., hours-DELAYS["S_G2_M_delay"])
    if productive > times[-1]:
        raise ValueError("Reference medium lacks observations through the required productive duration")
    return float(anchor*np.exp(np.interp(productive,times,np.log(counts/counts[0]))))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--switch-count", type=float, required=True)
    cmd.add_argument("--hours-since-switch", type=float, nargs="+", required=True)
    cmd.add_argument("--reference-hours", type=float, nargs="+", required=True)
    cmd.add_argument("--reference-counts", type=float, nargs="+", required=True)
    args = cmd.parse_args()
    expected = [forecast_count(args.switch_count,h,args.reference_hours,args.reference_counts)
                for h in args.hours_since_switch]
    print(json.dumps({"hours_since_switch":args.hours_since_switch,"predicted_counts":expected,
                      "assumed_recovery_delay_hours":DELAYS["S_G2_M_delay"]},indent=2))
