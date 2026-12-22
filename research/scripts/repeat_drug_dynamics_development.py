"""Reconstruct prior development experiments and align fixed horizons for dose-surface forecasts."""

import argparse
from pathlib import Path
import numpy as np
from count_warning_replication import curves_for
from repeat_drug_dynamics_data import FIELDS, bank


def target_at(t, y, clock):
    pos = np.searchsorted(t, clock)
    if pos < len(t) and t[pos] == clock:
        return y[pos]
    if pos == 0 or pos == len(t) or t[pos] - t[pos - 1] > 12:
        return np.nan
    return np.interp(clock, t[pos - 1 : pos + 1], y[pos - 1 : pos + 1])


def labels(roster, curves):
    cutoff = float(roster["cutoff"])
    actual = []
    for i, k in enumerate(zip(*(roster[c] for c in FIELDS))):
        t, y = curves[k]
        v = target_at(t, y, cutoff + 24)
        offset = 0.1 if k[0] == "Meyer" else 1.0
        actual.append(
            np.log2(v + offset) - roster["prefix"][i, -1]
            if np.isfinite(v) and v >= 0
            else np.nan
        )
    return np.array(actual)


def run(root):
    raw = root / "source"
    working = {}
    for site in ("HTS001", "HTS007", "HTS031", "Harvard"):
        full = curves_for(raw, site)
        for (plate, line, drug, dose, well), v in full.items():
            ident = (
                site,
                plate,
                line,
                "vehicle" if dose == 0 else drug.lower(),
                float(dose) * (1 if site == "Harvard" else 1e6),
                well,
            )
            if ident in working:
                raise ValueError("Duplicated historical well")
            working[ident] = v
    for cutoff in (24, 48, 64):
        result = bank(working, cutoff)
        result["actual"] = labels(result, working)
        np.savez_compressed(root / "development" / f"history_{cutoff}.npz", **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
