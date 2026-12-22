"""Evaluate forecast mitotic entry against observed events or verified horizon follow-up."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json
from size_division_transfer import ginzberg


def evaluate(table, interval, ids, methods):
    # NaN Mentry denotes unconfirmed mitosis. Traces ending before 24 h cannot
    # supply a negative 24 h label. Mentry is a distinct field from track length.
    events = (np.array(table["Mentry"], dtype=float)[ids] - 1.) * interval / 60.
    last = (np.asarray(table["cclength"], dtype=float)[ids] - 1.) * interval / 60.
    seen = np.isfinite(events)
    if np.any(events[seen] > last[seen] + interval / 60. + 1.e-8):
        raise ValueError("Observed mitosis follows the available track")
    complete = seen | (last >= 24.)
    binary = (events[complete] <= 24.).astype(int)
    scores = {}
    for name, v in methods.items():
        times, risk = np.array(v).T
        scores[name] = {"mae_h": float(np.mean(abs(events[seen] - times[seen]))),
                        "brier": float(np.mean((binary - risk[complete]) ** 2))}
    return {"n": len(ids), "confirmed_entries": int(sum(seen)), "known_at_24h": int(sum(complete)),
            "by_24h": int(sum(binary)), "scores": scores}


def summarize(acquisitions):
    names = next(iter(acquisitions.values()))["scores"].keys()
    equal, pooled = {}, {}
    for name in names:
        equal[name], pooled[name] = {}, {}
        for metric, count in (("mae_h","confirmed_entries"),("brier","known_at_24h")):
            scores = [v["scores"][name][metric] for v in acquisitions.values()]
            equal[name][metric] = float(np.mean(scores))
            pooled[name][metric] = float(np.average(scores, weights=[v[count] for v in acquisitions.values()]))
    return {"acquisitions": acquisitions, "equal_acquisition": equal, "pooled_cells": pooled}


def score(archive, frozen, expected):
    fingerprint = hashlib.sha256(frozen.read_bytes()).hexdigest()
    if fingerprint != expected:
        raise ValueError("Unrecognized forecast lock")
    fit = json.loads(gzip.decompress(frozen.read_bytes()))["lines"]
    report = {}
    for line in ("HeLa","RPE"):
        report[line] = {}
        for h in (0,12):
            panels = {}
            for shift in ((0,) if line == "HeLa" else (-1,0,1)):
                rows = {}
                for i, tab, dt in ginzberg(archive, line)[1:]:
                    locked = fit[line]["batches"][f"{i}_{h}"]
                    # Sensitivity reinterprets recorded event times on the same originally frozen cells.
                    rows[i] = evaluate(tab, dt + shift, np.array(locked["ids"], dtype=int), locked["methods"])
                panels[shift] = summarize(rows)
            report[line][h] = panels
    return {"receiver_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "forecast_sha256": fingerprint,
            "results": report}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","frozen","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--expected",required=True)
    args = p.parse_args()
    write_json(args.output, score(args.archive,args.frozen,args.expected))
