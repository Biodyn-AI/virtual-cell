"""Predict timing of a recorded mitosis using unambiguous earlier keratinocyte family events."""

import argparse
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from kinase_division import auc
from lineage_clock import load, save

AGES = (12, 18, 24)


def workbook_rows(path, limit):
    """Read the two published layouts using cached values, including fractional Excel days."""
    with ZipFile(path) as z:
        shared = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheets = ET.fromstring(z.read("xl/workbook.xml")).find("{*}sheets")
        rel = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        for sheet in list(sheets)[:limit]:
            target = rel[sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")]
            filename = target.lstrip("/") if target.startswith("/") else "xl/" + target
            root = ET.fromstring(z.read(filename))
            rows = []
            for row in root.findall(".//{*}sheetData/{*}row"):
                values = {}
                for c in row.findall("{*}c"):
                    v = c.findtext("{*}v")
                    if not v:
                        continue
                    col = 0
                    for letter in re.match("[A-Z]+", c.get("r"))[0]:
                        col = 26 * col + ord(letter) - 64
                    values[col] = (
                        shared[int(v)]
                        if c.get("t") == "s"
                        else (float(v) if c.get("t") not in ("str", "e") else v)
                    )
                rows.append(values)
            yield sheet.get("name"), rows


def clock(v):
    if isinstance(v, (int, float)):
        return float(v)
    match = re.fullmatch(r"\s*(?:(\d+)\s*d\s*)?(?:(\d+(?:\.\d+)?)\s*h\s*)?(?:(\d+)\s*m\s*)?", str(v), re.I)
    if not match or not any(match.groups()):
        return None
    d, h, m = (float(x or 0) for x in match.groups())
    return 24 * d + h + m / 60


def read_cells(path, adult, sheet_range=None):
    cells = []
    start, stop = sheet_range if sheet_range is not None else (0, 2 if adult else 4)
    for index, (sheet, rows) in enumerate(workbook_rows(path, stop)):
        if index < start:
            continue
        groups = {k: v for k, v in rows[0].items() if str(v).lower().startswith(("clone ", "colony "))}
        for j, row in enumerate(rows[2 if adult else 3 :]):
            for k, group in groups.items():
                generation = row.get(k)
                if not isinstance(generation, float) or not generation.is_integer():
                    continue
                if adult:
                    birth, done = clock(row.get(k + 1)), clock(row.get(k + 2))
                    interval = row.get(k + 3)
                else:

                    def time_at(pos):
                        d, h = row.get(pos), row.get(pos + 1)
                        return (d + h) * 24 if isinstance(d, float) and isinstance(h, float) else None

                    birth, done = time_at(k + 1), time_at(k + 3)
                    interval = row.get(k + 5)
                if birth is None:
                    continue
                # The books use text codes for lost/differentiated terminal cells.
                # A valid observed mitosis must also have a separately recorded interval.
                if not isinstance(interval, float) or done is None or done <= birth:
                    done = None
                elif abs(done - birth - interval) > 1.01:
                    done = None
                group_id = sheet + "/" + group
                cells.append(
                    {
                        "id": f"{group_id}/{j}",
                        "group": group_id,
                        "gen": int(generation),
                        "born": round(birth, 5),
                        "end": None if done is None else round(done, 5),
                    }
                )
    return cells


def relatives(cells):
    ended, born = defaultdict(list), defaultdict(list)
    for c in cells:
        if c["end"] is not None:
            ended[c["group"], c["gen"] + 1, c["end"]].append(c)
        born[c["group"], c["gen"], c["born"]].append(c)
    links = {}
    for c in cells:
        key = (c["group"], c["gen"], c["born"])
        moms = ended[key]
        sibs = born[key]
        mother = moms[0] if len(moms) == 1 else None
        sister = next((s for s in sibs if s["id"] != c["id"]), None) if mother and len(sibs) == 2 else None
        links[c["id"]] = (mother, sister)
    return links


def known_intervals(cell, age, links):
    m, s = links[cell["id"]]
    mother = m["end"] - m["born"] if m and m["gen"] > 1 else None
    sister = s["end"] - s["born"] if s and s["end"] is not None and s["end"] <= cell["born"] + age else None
    return mother, sister


def histories(cells):
    links = relatives(cells)
    out = []
    for c in cells:
        if c["gen"] <= 1:
            continue
        for age in AGES:
            if c["end"] is not None and c["end"] - c["born"] <= age:
                continue
            m, s = known_intervals(c, age, links)
            out.append(
                {"id": c["id"], "group": c["group"], "age": age, "born": c["born"], "mother": m, "sister": s}
            )
    return out


def bank(rows, cells):
    times = {c["id"]: c["end"] - c["born"] for c in cells if c["end"] is not None}
    banks = {}
    for age in AGES:
        rr = sorted((r for r in rows if r["age"] == age and r["id"] in times), key=lambda r: times[r["id"]])
        banks[age] = {
            k: np.array([r[k] if r[k] is not None else np.nan for r in rr]) for k in ("mother", "sister")
        }
        banks[age]["time"] = np.array([times[r["id"]] for r in rr])
    return banks


def estimate(r, b, width=None, sister=True, with_time=True):
    times = b["time"]
    weight = np.ones(len(times))
    if width:
        # Partially pool with all donors; sparse family configurations cannot
        # support an arbitrarily sharp conditional estimate.
        for col in ("mother", "sister") if sister else ("mother",):
            if r[col] is None:
                if col == "sister" and np.sum(np.isnan(b[col])) >= 20:
                    weight *= np.where(np.isnan(b[col]), 1.0, 0.1)
                continue
            observed = np.isfinite(b[col])
            if observed.sum() >= 20:
                delta = np.nan_to_num(b[col] - r[col], nan=0.0)
                weight *= np.where(observed, 0.02 + 0.98 * np.exp(-0.5 * (delta / width) ** 2), 0.05)
    mass = weight.sum()
    probability = float(weight[times <= r["age"] + 6].sum() / mass)
    if not with_time:
        return probability
    median = float(times[np.searchsorted(np.cumsum(weight), mass / 2)] - r["age"])
    return [probability, median]


def tuning(rows, cells):
    groups = {g: i % 5 for i, g in enumerate(sorted({r["group"] for r in rows}))}
    truth = {c["id"]: c["end"] - c["born"] for c in cells if c["end"] is not None}
    costs = defaultdict(list)
    for fold in range(5):
        train = [r for r in rows if groups[r["group"]] != fold]
        candidates = [r for r in rows if groups[r["group"]] == fold and r["id"] in truth]
        b = bank(train, cells)
        for width in (2.0, 4.0, 8.0, 16.0):
            for family in (False, True):
                yy = np.array([truth[r["id"]] <= r["age"] + 6 for r in candidates])
                p = [estimate(r, b[r["age"]], width, family, False) for r in candidates]
                costs[family, width].append(np.mean((yy - p) ** 2))
    return {
        name: min((2.0, 4.0, 8.0, 16.0), key=lambda w: np.mean(costs[flag, w]))
        for name, flag in (("family", True), ("maternal", False))
    }


def freeze(donor_path, recipient_path):
    donor = read_cells(donor_path, False)
    recipient = read_cells(recipient_path, True)
    donor_rows = histories(donor)
    widths = tuning(donor_rows, donor)
    banks = bank(donor_rows, donor)
    rr = histories(recipient)
    completed = [c for c in recipient if c["gen"] > 1 and c["end"] is not None]
    ends = np.array([c["end"] for c in completed])
    groups = np.array([c["group"] for c in completed])
    durations = np.array([c["end"] - c["born"] for c in completed])
    for r in rr:
        age = r["age"]
        b = banks[age]
        empirical = estimate(r, b)
        maternal = estimate(r, b, widths["maternal"], False)
        family = estimate(r, b, widths["family"])
        observed = durations[(ends <= r["born"] + age) & (groups != r["group"]) & (durations > age)]
        local = (
            [float(np.mean(observed <= age + 6)), float(np.median(observed) - age)]
            if len(observed) >= 20
            else empirical
        )
        pred = {
            "donor_empirical": empirical,
            "local": local,
            "family": family,
            "maternal": maternal,
            "family_local_mean": np.mean([family, local], axis=0).tolist(),
        }
        for name, t in (
            ("mother_clock", r["mother"]),
            ("sister_or_mother", r["sister"] if r["sister"] is not None else r["mother"]),
            ("24h_clock", 24.0),
        ):
            pred[name] = empirical if t is None else [float(t <= age + 6), max(0.0, t - age)]
        r["predictions"] = pred
    return {
        "widths_h": widths,
        "donor_n": len(donor),
        "donor_colonies": len({c["group"] for c in donor}),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (donor_path, recipient_path)
        },
        "rows": rr,
    }


def summarize(rr):
    if not rr:
        return None
    y = np.array([r["outcome"] for r in rr])
    remain = np.array([r["remaining"] for r in rr])
    return {
        "n": len(rr),
        "divisions_6h": int(y.sum()),
        "cells": len({r["id"] for r in rr}),
        "colonies": len({r["group"] for r in rr}),
        "scores": {
            k: {
                "brier": float(np.mean((p[:, 0] - y) ** 2)),
                "auc": auc(y, p[:, 0]) if 0 < sum(y) < len(y) else None,
                "remaining_mae_h": float(np.mean(abs(remain - p[:, 1]))),
            }
            for k in rr[0]["predictions"]
            for p in [np.array([r["predictions"][k] for r in rr])]
        },
    }


def score(frozen, path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != frozen["source_sha256"][path.name]:
        raise ValueError("Changed workbook")
    cc = read_cells(path, True)
    by_id = {c["id"]: c for c in cc}
    scored = []
    for r in frozen["rows"]:
        c = by_id[r["id"]]
        if c["end"] is None:
            continue
        remaining = c["end"] - c["born"] - r["age"]
        if remaining <= 0:
            raise ValueError("Cell left risk set")
        scored.append({**r, "outcome": int(remaining <= 6), "remaining": remaining})
    return {
        "all": summarize(scored),
        "by_age": {a: summarize([r for r in scored if r["age"] == a]) for a in AGES},
        "by_sheet": {
            s: summarize([r for r in scored if r["group"].split("/")[0] == s]) for s in ("EXP", "DIF")
        },
        "sister_observed": summarize([r for r in scored if r["sister"] is not None]),
        "per_colony": {
            g: summarize([r for r in scored if r["group"] == g]) for g in sorted({r["group"] for r in scored})
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--sha")
    a = p.parse_args()
    recipient = a.folder / "adult-s3.xlsx"
    if a.mode == "freeze":
        out = freeze(a.folder / "roshan-s1.xlsx", recipient)
    else:
        if not a.frozen or hashlib.sha256(a.frozen.read_bytes()).hexdigest() != a.sha:
            p.error("Changed forecast")
        out = {"frozen_sha256": a.sha, **score(load(a.frozen), recipient)}
    save(a.output, out)
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
