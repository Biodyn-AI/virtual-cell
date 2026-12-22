"""Examine the independent phase-area readout for the Berlin forecast reversals after release."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from repeat_three_clock_release import verify

HOURS = (0, 12, 24, 36)


def measured(rows, vessel, label):
    # A single author HCC38 fluorescence-matched sheet prefixes its exact vessel header with a period.
    metadata = [r[0].removeprefix(".") for r in rows[:12] if r and isinstance(r[0], str)]
    if f"Vessel Name: {vessel}" not in metadata or not any(
        t.startswith("Metric:") and t.endswith("Confluence (%)") for t in metadata
    ):
        return None
    headers = [(i, r) for i, r in enumerate(rows) if label in r and "Elapsed" in r]
    if len(headers) != 1:
        return None
    i, header = headers[0]
    if header.count(label) != 1:
        return None
    j = header.index(label)
    clock = max(k for k in range(j) if header[k] == "Elapsed")
    matched = {}
    for physical in rows[i + 1:]:
        if len(physical) <= j or physical[clock] not in HOURS:
            continue
        t = physical[clock]
        if t in matched:
            raise ValueError(f"Repeated original clock for {vessel} {label}")
        matched[t] = physical[j]
    if set(matched) != set(HOURS) or any(
        not isinstance(v, (int, float)) or not 0 <= v <= 100 for v in matched.values()
    ):
        return None
    return [float(matched[t]) for t in HOURS]


def review(stage, source):
    verify(stage, source)
    source_rows = json.loads((source / "Berlin/early_projection.json").read_text())["rows"]
    held = pd.read_csv(stage / "receiving/berlin_held.csv").set_index("group_id")
    grouped = collections.defaultdict(list)
    for r in source_rows:
        grouped[r["file"], r["sheet"]].append(r)
    aligned = []
    missing = []
    for (name, sheet), entries in grouped.items():
        book = openpyxl.load_workbook(source / "Berlin/original_blinded" / name, read_only=True, data_only=True)
        try:
            rows = list(book[sheet.replace("CellNr_", "Conf_")].values)
        finally:
            book.close()
        for r in entries:
            group_id = json.dumps(["Berlin", r["date"], r["vessel"], r["well"]], separators=(",", ":"))
            cf = measured(rows, r["vessel"], r["drug_label"])
            if cf is None:
                missing.append(group_id)
                continue
            counts = [r["samples"][str(h)] for h in HOURS[:-1]] + [held.at[group_id, "count36"]]
            aligned.append({
                "group_id": group_id, "date": r["date"], "line": r["line"],
                **{f"nuclei{h}": float(v) for h, v in zip(HOURS, counts, strict=True)},
                **{f"confluence{h}": v for h, v in zip(HOURS, cf, strict=True)},
            })
    frame = pd.DataFrame(aligned)
    frame.to_csv(stage / "repro/berlin_phase_confluence.csv", index=False)
    summary = {}
    for date, part in frame.groupby("date"):
        intervals = {}
        for start,end in zip(HOURS[:-1],HOURS[1:],strict=True):
            count_change = part[f"nuclei{end}"] - part[f"nuclei{start}"]
            cov_change = part[f"confluence{end}"] - part[f"confluence{start}"]
            intervals[f"{start}-{end}"] = {
                "median_nuclei_log2_ratio": float(np.median(np.log2((part[f"nuclei{end}"]+1)/(part[f"nuclei{start}"]+1)))),
                "median_confluence_percentage_point_change": float(np.median(cov_change)),
                "count_falls": int((count_change < 0).sum()),
                "confluence_falls": int((cov_change < 0).sum()),
                "both_fall": int(((count_change < 0) & (cov_change < 0)).sum()),
            }
        summary[date] = {"wells": len(part), "lines": sorted(part.line.unique()), "intervals": intervals}
    report = {"scope": "Post-release matched brightfield confluence diagnostic only. This variable was excluded from every forecast.",
              "aligned":len(frame), "unavailable":missing, "dates":summary}
    (stage / "repro/berlin_phase_review.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    review(args.stage,args.source)
