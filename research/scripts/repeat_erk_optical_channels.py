"""Reconstruct the native single-cell nuclear and neighborhood signal on earlier Curie pulses."""

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import curie_rows, digest
from scipy.stats import spearmanr


def selected_tracks(text):
    selected = {}
    dataset = None
    position = None
    for line in text.splitlines():
        if match := re.search(r"strcmpi\(params\.dataset,\s*'([^']+)'", line):
            dataset = match[1]
            position = None
        if match := re.search(r"strcmpi\(params\.stage_position,\s*'([^']+)'", line):
            position = match[1]
        if match := re.search(r"^\s*nuclei_selected\s*=\s*\[([^\]]+)\]", line):
            selected[dataset + "_" + position] = {int(x) for x in match[1].split()}
    return selected


def optical_changes(nuclear, ring):
    valid = (np.isfinite(nuclear) & np.isfinite(ring) & (nuclear > 0) & (ring > 0)).all(
        axis=1
    )
    n, r = nuclear[valid], ring[valid]
    nuc = np.log2(np.median(n[:, :3], axis=1) / n[:, -1])
    peri = np.log2(r[:, -1] / np.median(r[:, :3], axis=1))
    # Using separate baseline medians yields an exact decomposition on the same cells.
    return valid, nuc, peri, nuc + peri


def check(root, source):
    native = json.loads((root / "source_physical.json").read_text())["Curie"]["files"]
    archive = source / "Curie_DataAnalysisScripts.zip"
    if digest(archive) != native["DataAnalysisScripts.zip"]["sha256"]:
        raise ValueError("Different published analysis source")
    with zipfile.ZipFile(archive) as z:
        selected = selected_tracks(
            z.read("DataAnalysisScripts/setup_shared_inputs.m").decode()
        )
    records = []
    audit = {}
    for folder in sorted((root / "fields").glob("Main*")):
        field = folder.name
        info = json.loads((folder / "source_registry.json").read_text())["field"]
        c = info["events"]["calibration"]
        times = {t + d for t in c for d in (-6, -4, -2, 2, 4, 6, 8, 10)}
        unavailable = {t + d for t in info["events"]["held"] for d in (10, 12)}
        if times & unavailable:
            raise ValueError("Later response present in optical diagnostic")
        for suffix in ("NucleiIDs", "ERKintensities"):
            name = field + "_" + suffix + ".csv"
            if digest(source / ("Curie_" + name)) != native[name]["sha256"]:
                raise ValueError("Changed original intensity file")
        rows, pairing = curie_rows(source, field, times, include_ring=True)
        old = pd.read_csv(folder / "early.csv.gz", float_precision="round_trip")
        keys = ["minute", "track"]
        observed = rows.set_index(keys).nucleus.sort_index()
        recorded = old[old.minute.isin(times)].set_index(keys).nucleus.sort_index()
        if not observed.index.equals(recorded.index) or not np.array_equal(
            observed, recorded, equal_nan=True
        ):
            raise ValueError("Original nuclear measurements differ")
        n = rows.pivot(index="track", columns="minute", values="nucleus")
        r = rows.pivot(index="track", columns="minute", values="ring").reindex(
            index=n.index
        )
        for i, t in enumerate(c):
            for lag in (2, 4, 6, 8, 10):
                clocks = [t - 6, t - 4, t - 2, t + lag]
                good, nuc, ring, ratio = optical_changes(
                    n.reindex(columns=clocks).to_numpy(),
                    r.reindex(columns=clocks).to_numpy(),
                )
                ids = n.index.to_numpy()[good]
                for group, mask in (
                    ("all", np.ones(len(ids), bool)),
                    ("author_selected", np.isin(ids, list(selected[field]))),
                ):
                    if not mask.any():
                        continue
                    a, b, v = nuc[mask], ring[mask], ratio[mask]
                    corr = (
                        float(spearmanr(a, v).statistic)
                        if len(a) > 2 and np.ptp(a) > 0 and np.ptp(v) > 0
                        else None
                    )
                    records.append(
                        {
                            "acquisition": info["acquisition"],
                            "field": field,
                            "event": t,
                            "third": min(2, 3 * i // len(c)),
                            "dose": info["levels"][info["pulses"].index(t)],
                            "lag": lag,
                            "group": group,
                            "cells": int(mask.sum()),
                            "nuclear": float(np.median(a)),
                            "ring": float(np.median(b)),
                            "ratio": float(np.median(v)),
                            "paired_nuclear_ratio_spearman": corr,
                        }
                    )
        audit[field] = {
            **pairing,
            "verified_historical_nuclear_samples": len(observed),
            "published_ids": len(selected[field]),
        }
    frame = pd.DataFrame(records)
    out = root / "repro/optical_channel_events.csv"
    frame.to_csv(out, index=False)
    summaries = {}
    for (acq, group), sub in frame.groupby(["acquisition", "group"]):
        ten = sub[sub.lag == 10]
        cols = ["nuclear", "ring", "ratio", "paired_nuclear_ratio_spearman"]
        # Positions sharing an acquisition pulse are technical replicates.
        en = ten.groupby(["event", "dose", "third"])[cols].mean().reset_index()
        summaries[acq + "/" + group] = {
            "n_event_field_cells_10m": int(ten.cells.sum()),
            "pulses": len(en),
            "equal_pulse_mean": en[cols].mean().to_dict(),
            "equal_pulse_by_dose": en.groupby("dose")[cols]
            .mean()
            .to_dict(orient="index"),
            "equal_pulse_by_third": en.groupby("third")[cols]
            .mean()
            .to_dict(orient="index"),
            "equal_pulse_by_lag": sub.groupby(["event", "lag"])[cols]
            .mean()
            .groupby(level="lag")
            .mean()
            .to_dict(orient="index"),
        }
    immutable(
        root / "repro/optical_channel_report.json",
        {
            "design": digest(root / "repro/optical_channel_check.md"),
            "published_analysis_archive": digest(archive),
            "event_file": digest(out),
            "physical_audit": audit,
            "historical": summaries,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    check(a.root, a.source)
