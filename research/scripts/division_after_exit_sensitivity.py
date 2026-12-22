"""Recheck six-hour division forecasts after dropping recipients with a prior G2 exit."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from daughter_reporter_history import archived_baseline, eligible, neighbors, training
from daughter_reporter_source import ARMS, INTERMEDIATE, SHEETS, SOURCE_SHA, paired_cells
from lineage_clock import load, save
from rb_independent_division import digest


def at_risk(rows, exits):
    return np.array([exits[r["id"]] is None or r["hour"] < exits[r["id"]] for r in rows])


def score(workbook, cornwell, models, old_report):
    from openpyxl import load_workbook

    ledgers = load(cornwell)
    if digest(workbook) != SOURCE_SHA or ledgers["source_sha256"] != SOURCE_SHA:
        raise ValueError("Cornwell source or input ledger differs from the frozen release")
    previous, reported = load(models), load(old_report)
    if reported["source_sha256"]["cornwell"] != digest(cornwell):
        raise ValueError("Reference scores used a different Cornwell decision ledger")
    audit = {}
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        for arm, sheet in zip(ARMS, SHEETS):
            exits = {ident: exit_time for ident, _, _, exit_time, _, _ in paired_cells(book, sheet)}
            rows = [r for r in eligible(ledgers["groups"][arm], True) if r["hour"] in INTERMEDIATE]
            keep = at_risk(rows, exits)
            donor = training(ledgers["groups"], arm)
            pred = {"deployed_level": archived_baseline(rows, previous, arm),
                    "neighbors_velocity": neighbors(donor, rows, "velocity", True),
                    "neighbors_paired_velocity": neighbors(donor, rows, "paired_velocity", True)}
            hour = np.array([r["hour"] for r in rows])
            y = np.array([r["y"] for r in rows])
            per_clock = {}
            for h in INTERMEDIATE:
                original = hour == h
                selected = original & keep
                scores = {key: float(np.mean((values[original] - y[original])**2)) for key, values in pred.items()}
                for key, value in scores.items():
                    expected = reported["arms"][arm]["intermediate"]["all"]["strata"][str(h)]["methods"][key]["brier"]
                    if not np.isclose(value, expected, rtol=0., atol=1e-12):
                        raise ValueError(f"Original score mismatch in {arm} at {h} hours for {key}")
                per_clock[str(h)] = {"original": int(original.sum()), "at_risk": int(selected.sum()),
                                     "confirmed_divisions": int(y[selected].sum()), "original_brier": scores,
                                     "at_risk_brier": {k: float(np.mean((v[selected] - y[selected])**2)) for k, v in pred.items()}}
            audit[arm] = {"annotated_g2_exit_cells": sum(e is not None for e in exits.values()),
                          "source_cells": len(exits), "rejected": int((~keep).sum()), "clocks": per_clock,
                          "excluded_cumulative_by_clock": dict(Counter(str(r["hour"]) for r, ok in zip(rows, keep) if not ok)),
                          "equal_clock_at_risk_brier": {k: float(np.mean([m["at_risk_brier"][k] for m in per_clock.values()])) for k in pred}}
    finally:
        book.close()
    return {"inputs_sha256": {p.name: digest(p) for p in (workbook, cornwell, models, old_report)}, "arms": audit}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("workbook", "cornwell", "models", "old_report", "output"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    save(a.output, score(a.workbook, a.cornwell, a.models, a.old_report))
