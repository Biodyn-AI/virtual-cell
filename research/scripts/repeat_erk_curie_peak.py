"""Measure the original 15-frame Curie peak endpoint only on eligible calibration windows."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_erk_optical_channels import selected_tracks
from repeat_erk_pulse_source import curie_rows, digest


def complete_peaks(ring, nuclear):
    valid = (np.isfinite(ring) & np.isfinite(nuclear) & (ring > 0) & (nuclear > 0)).all(
        axis=1
    )
    ratio = ring[valid] / nuclear[valid]
    which = np.argmax(ratio, axis=1)
    return valid, ratio.max(axis=1) - ratio[:, 0], ratio[:, 5] - ratio[:, 0], 2 * which


def analyze(root, source):
    src = source / "Curie_DataAnalysisScripts.zip"
    physical = json.loads((root / "source_physical.json").read_text())["Curie"]["files"]
    if digest(src) != physical["DataAnalysisScripts.zip"]["sha256"]:
        raise ValueError("Original source differs")
    with zipfile.ZipFile(src) as z:
        selected = selected_tracks(
            z.read("DataAnalysisScripts/setup_shared_inputs.m").decode()
        )
    records = []
    for folder in sorted((root / "fields").glob("Main*")):
        field = folder.name
        info = json.loads((folder / "source_registry.json").read_text())["field"]
        boundary = min(info["events"]["held"]) - 6
        historical = [t for t in info["events"]["calibration"] if t + 30 < boundary]
        clocks = {t + d for t in historical for d in range(0, 32, 2)}
        if not clocks or max(clocks) >= boundary:
            raise ValueError("Published peak interval overlaps receiving period")
        for suffix in ("NucleiIDs", "ERKintensities"):
            name = field + "_" + suffix + ".csv"
            if digest(source / ("Curie_" + name)) != physical[name]["sha256"]:
                raise ValueError("Changed original measurement")
        rows, _ = curie_rows(source, field, clocks, include_ring=True)
        n = rows.pivot(index="track", columns="minute", values="nucleus")
        r = rows.pivot(index="track", columns="minute", values="ring").reindex(
            index=n.index
        )
        for t in historical:
            for tag, shift in (("primary", 0), ("one_frame", 2)):
                minutes = t + shift + 2 * np.arange(15)
                nucleus = n.reindex(columns=minutes).to_numpy()
                ring = r.reindex(columns=minutes).to_numpy()
                good, peak, ten, when = complete_peaks(ring, nucleus)
                starts = (
                    np.isfinite(nucleus[:, 0])
                    & (nucleus[:, 0] > 0)
                    & np.isfinite(ring[:, 0])
                    & (ring[:, 0] > 0)
                )
                for label, selection in (
                    ("all", np.ones(len(n), bool)),
                    (
                        "author_selected",
                        np.isin(n.index.to_numpy(), list(selected[field])),
                    ),
                ):
                    keep = selection[good]
                    if not keep.any():
                        continue
                    records.append(
                        {
                            "field": field,
                            "acquisition": info["acquisition"],
                            "time": t,
                            "dose": info["levels"][info["pulses"].index(t)],
                            "alignment": tag,
                            "group": label,
                            "original_start": int((starts & selection).sum()),
                            "complete": int(keep.sum()),
                            "median_peak_height": float(np.median(peak[keep])),
                            "median_ten_minute_height": float(np.median(ten[keep])),
                            "median_time_to_max": float(np.median(when[keep])),
                            "fraction_max_in_second_half": float(
                                np.mean(when[keep] >= 16)
                            ),
                        }
                    )
    df = pd.DataFrame(records)
    f = root / "repro/curie_published_peak_events.csv"
    df.to_csv(f, index=False)
    cols = [
        "median_peak_height",
        "median_ten_minute_height",
        "median_time_to_max",
        "fraction_max_in_second_half",
    ]
    summaries = {}
    for (acquisition, align, label), v in df.groupby(
        ["acquisition", "alignment", "group"]
    ):
        events = v.groupby(["dose", "time"])[cols].mean().reset_index()
        summaries["/".join((acquisition, align, label))] = {
            "starting_samples": int(v.original_start.sum()),
            "complete_samples": int(v.complete.sum()),
            "pulses": len(events),
            "equal_pulse_average": events[cols].mean().to_dict(),
            "by_dose": events.groupby("dose")[cols].mean().to_dict(orient="index"),
        }
    immutable(
        root / "repro/curie_published_peak_report.json",
        {
            "design": digest(root / "repro/curie_published_peak_check.md"),
            "published_code": digest(src),
            "events": digest(f),
            "historical": summaries,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    analyze(a.root, a.source)
