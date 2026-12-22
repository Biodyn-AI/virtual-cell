"""Evaluate frozen nuclear-marker growth forecasts in three held live acquisitions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

from hms48_source import archive_rows
from hms48_source_transfer import match_dose
from lineage_clock import load, save
from rb_growth_gate_model import GRIDS
from rb_independent_division import digest

LIVE = {1408: "677b9370ea0251444828820d274c4ea4567597d211926ac2b46729c58aa01b7e",
        1409: "be510bc6ceb336c8a889dbf6e3ae99da73b5addedfeade7698fb780a56f73b47",
        1410: "2cdeb112861853fa53256b68c7290a478e1aa36e4ed797944171e0a951c67e2f"}
FIXED_COUNT_SHA = "3cacb5337347eef520b24df3d105100c46ce887d405a916f3dbdfcb052d95ac5"


def bracket(hours, values, clock):
    if len(hours) < 2 or hours[0] > clock or hours[-1] < clock:
        raise ValueError("Missing two-sided nonextrapolated live bracket")
    return float(np.interp(clock, hours, values))


def prefix_gain(hours, values, end):
    # Use only readings actually available by 24 h, even when the interpolated
    # target denominator at exactly 24 h needs a later visit.
    use = hours <= 24.
    t, v = hours[use], values[use]
    if len(t) < 2 or v[-1] <= 0:
        raise ValueError("Missing positive live prefix")
    previous = bracket(t, v, t[-1] - 12)
    if previous <= 0:
        raise ValueError("Nonpositive live prefix denominator")
    return float((end - 24) * np.log2(v[-1] / previous) / 12)


def live_curves(raw, accession):
    screen = accession + 18901
    if digest(raw / f"LDS-{accession}.tar.gz") != LIVE[accession]:
        raise ValueError("Unexpected live source")
    measurements = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for row in archive_rows(raw, accession, screen):
        name = row["Small Molecule Name"]
        if not name:
            continue
        dose = float(row["Small Mol Concentration (uM)"])
        condition = ("Paclitaxel" if name == "Taxol" else name, dose)
        measurements[condition][row["Assay Plate"]][float(row["Time Point (hr)"])][row["Assay Well"]].append(
            float(row["Relative Cell Count"]))
    curves = {}
    for condition, plates in measurements.items():
        if len(plates) != 2:
            raise ValueError("Expected two separately acquired technical plates")
        curves[condition] = []
        for plate, visits in sorted(plates.items()):
            times = np.array(sorted(visits))
            wells = sorted(visits[times[0]])
            if any(sorted(visits[t]) != wells for t in times):
                raise ValueError("Changing live-well identities within a target series")
            values = np.array([mean(mean(v) for v in visits[t].values()) for t in times])
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite plate-normalized count")
            curves[condition].append((plate, wells, times, values))
    return curves


def assay_response(plates, end):
    initial = mean(bracket(t, v, 24.) for _, _, t, v in plates)
    final = mean(bracket(t, v, end) for _, _, t, v in plates)
    if min(initial, final) <= 0:
        raise ValueError("Nonpositive live relative count")
    momentum = mean(prefix_gain(t, v, end) for _, _, t, v in plates)
    return dict(observed=float(np.log2(final / initial)), prefix=momentum,
                plate_wells={p: w for p, w, _, _ in plates})


def balanced(records):
    """Average each dose within compound, and each compound and screen equally."""
    result = {}
    for name in sorted({m for r in records for m in r["predictions"]}):
        groups = defaultdict(list)
        for r in records:
            if name in r["predictions"]:
                forecast, target = r["predictions"][name], r["observed"]
                groups[r["drug"], r["screen"]].append(
                    (abs(forecast - target), abs(2**forecast - 2**target), forecast - target))
        block = np.mean([np.mean(v, axis=0) for v in groups.values()], axis=0)
        result[name] = dict(zip(("log2_mae", "fold_mae", "log2_bias"), map(float, block)),
                            decisions=sum(map(len, groups.values())), compound_screens=len(groups))
    return result


def score(raw, frozen, fixed_path):
    if digest(fixed_path) != FIXED_COUNT_SHA:
        raise ValueError("Unexpected historical 24–48 h fixed-count benchmark")
    historical = {(r["compound"], r["fixed_uM"]): r["fixed_log2_change"]
                  for r in json.loads(fixed_path.read_bytes())["records"]}
    receivers = {str(a + 18901): live_curves(raw, a) for a in LIVE}
    outcome = {}
    for end in GRIDS:
        records, excluded = [], []
        for source in frozen["records"]:
            drug, dose = source["drug"], source["dose"]
            matches = {s: match_dose((drug, dose), g) for s, g in receivers.items()}
            if not all(matches.values()):
                excluded.append(dict(drug=drug, dose=dose, reason="no common unique dose within 1%"))
                continue
            observed = {s: assay_response(g[matches[s]], end) for s, g in receivers.items()}
            for s, target in observed.items():
                pred = source["predictions"][str(end)].copy()
                pred["prefix"] = target["prefix"]
                pred["peers"] = mean(r["observed"] for k, r in observed.items() if k != s)
                pred["peers_plus_pRB"] = .5 * (pred["peers"] + pred["pRB"])
                if end == 48:
                    pred["fixed_count_24_48"] = historical[drug, dose]
                records.append(dict(drug=drug, dose=dose, live_dose=matches[s][1], screen=s,
                                    observed=target["observed"], plate_wells=target["plate_wells"], predictions=pred))
        drugs = sorted({r["drug"] for r in records})
        outcome[str(end)] = dict(summary=balanced(records), records=records, excluded=excluded,
            by_drug={d: balanced([r for r in records if r["drug"] == d]) for d in drugs},
            by_screen={s: balanced([r for r in records if r["screen"] == s]) for s in receivers},
            omit_drug={d: balanced([r for r in records if r["drug"] != d]) for d in drugs})
    return dict(grids=outcome, live_sources=LIVE, fixed_count_sha256=FIXED_COUNT_SHA)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "frozen", "fixed_comparator", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    if digest(args.frozen) != args.sha256:
        cli.error("Frozen molecular forecasts differ from the specified lock")
    report = score(args.raw, load(args.frozen), args.fixed_comparator)
    report["frozen_sha256"] = args.sha256
    save(args.output, report)
