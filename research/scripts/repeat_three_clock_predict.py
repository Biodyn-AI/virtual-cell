"""Forecast nuclear counts at hour 36 using only measured 0-, 12- and 24-hour counts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def leave_one_out(values):
    """Median of the other members of each group, using one sort for all omissions."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError("A peer median requires at least one other observation")
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    rank = np.arange(n)
    lower, upper = (n - 2) // 2, (n - 1) // 2
    # When the omitted member precedes a middle element, its old index moves up by one.
    sorted_medians = (
        sorted_values[lower + (rank <= lower)] + sorted_values[upper + (rank <= upper)]
    ) / 2
    medians = np.empty(n)
    medians[order] = sorted_medians
    return medians


def forecast(rows):
    if not rows:
        raise ValueError("Provide at least one measured culture")
    required = {"group_id", "date", "line", "count0", "count12", "count24"}
    if any(
        not required.issubset(r)
        or any(k.lower().startswith("count") and k not in required for k in r)
        for r in rows
    ):
        raise ValueError("Use physical IDs and only the three observed count columns")
    identity = [r["group_id"] for r in rows]
    if len(identity) != len(set(identity)) or any(
        not str(r[k]).strip() for r in rows for k in ("group_id", "date", "line")
    ):
        raise ValueError(
            "Physical identifiers must be unique and dates and cell lines complete"
        )
    counts = np.array([[float(r["count" + str(h)]) for h in (0, 12, 24)] for r in rows])
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("All three original counts must be nonnegative and finite")
    dates = np.array([r["date"] for r in rows])
    lines = np.array([r["line"] for r in rows])
    logged = np.log2(counts + 1)
    first, last = np.diff(logged, axis=1).T
    average = (first + last) / 2
    line_members, date_line_members = defaultdict(list), defaultdict(list)
    for i, (date, line) in enumerate(zip(dates, lines, strict=True)):
        line_members[line].append(i)
        date_line_members[(date, line)].append(i)
    recent_peer, broad_peer = average.copy(), average.copy()
    for members in line_members.values():
        if len(members) > 1:
            recent_peer[members] = leave_one_out(last[members])
            broad_peer[members] = leave_one_out(average[members])
    density = np.empty(len(rows))
    for members in date_line_members.values():
        if len(members) > 1:
            recent_peer[members] = leave_one_out(last[members])
        offsets = logged[members] - np.median(logged[members], axis=0)
        old, new = offsets[:, :-1], offsets[:, 1:]
        retention = np.clip((np.sum(old * new) + 4) / (np.sum(old**2) + 4), 0, 1)
        slowdown = np.clip(
            np.sum(first[members] * (last[members] - first[members]))
            / (np.sum(first[members] ** 2) + 4),
            -1,
            0,
        )
        density[members] = (retention - 1) * offsets[:, -1] + slowdown * last[members]
    peer = (average + recent_peer + broad_peer) / 3
    variance = (1 / (counts[:, 1] + 1) + 1 / (counts[:, 2] + 1)) / np.log(2) ** 2
    reliability = 0.24**2 / (0.24**2 + variance)
    change = reliability * last + (1 - reliability) * peer + 0.5 * density
    expected = np.maximum(0, (counts[:, -1] + 1) * np.exp2(change) - 1)
    return [
        {
            "group_id": key,
            "predicted_count36": float(value),
            "predicted_log2_change": float(np.log2((value + 1) / (baseline + 1))),
        }
        for key, value, baseline in zip(identity, expected, counts[:, -1], strict=True)
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observed", type=Path)
    cli.add_argument("output", type=Path)
    p = cli.parse_args()
    if p.observed.resolve() == p.output.resolve():
        raise ValueError("Choose a separate forecast output")
    with p.observed.open() as stream:
        values = forecast(list(csv.DictReader(stream)))
    with p.output.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=values[0].keys())
        writer.writeheader()
        writer.writerows(values)
