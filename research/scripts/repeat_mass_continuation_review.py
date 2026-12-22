"""Independently recover original and mass-blind camera associations from the two publishers."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from repeat_mass_continuation_seal import digest, validate
from repeat_morphology_mass_prefix_review import location


def closest(values, target):
    if len(values) == 0:
        return None
    d = abs(values - target)
    take = np.flatnonzero(d <= min(d) + 1e-8)
    if min(d) > 1 / 6 + 1e-8:
        return None
    i = int(take[np.argmin(values[take])])
    return i if np.sum(values == values[i]) == 1 else None


def neighbors(a, b):
    if not len(a) or not len(b):
        return {}
    ds, j = cKDTree(b[:, 3:5]).query(a[:, 3:5], k=2)
    rs, i = cKDTree(a[:, 3:5]).query(b[:, 3:5], k=2)
    return {
        int(a[s, 6]): int(b[t, 6])
        for s, t in enumerate(j[:, 0])
        if ds[s, 0] <= 40
        and ds[s, 1] - ds[s, 0] > 1e-10
        and i[t, 0] == s
        and rs[t, 1] - rs[t, 0] > 1e-10
    }


def endpoint(points, cells):
    points = np.column_stack([points, np.arange(len(points))])
    frame = points[:, 0].astype(int)
    all_frames = np.unique(frame)
    table = {int(f): points[frame == f] for f in all_frames}
    times = np.array([v[0, 1] for v in table.values()])
    links = {}
    out = {}
    for r in cells:
        k = r["track_id"]
        site = r["site"]
        origin = float(r["origin_hours"])
        native = points[points[:, 2] == int(r["native_id"])]
        start = int(r["decision_frame"])
        decision = native[native[:, 0] == start]
        if len(decision) != 1:
            raise ValueError("Unknown eight-hour physical object")
        if site == "York":
            target = int(r["origin_frame"]) + 120
            endframe = target if target in table else None
            original = native[native[:, 0] == target]
            ended = int(target > all_frames[-1])
        else:
            ti = closest(times, origin + 12)
            endframe = None if ti is None else int(all_frames[ti])
            ci = closest(native[:, 1], origin + 12)
            original = native[[]] if ci is None else native[[ci]]
            ended = int(origin + 12 > times.max() + 1 / 6 + 1e-8)
        official = int(
            len(original) == 1 and np.isfinite(original[0, 5]) and original[0, 5] > 0
        )
        idx = None
        if endframe is not None:
            idx = int(decision[0, 6])
            for f in range(start, endframe):
                if f not in links:
                    a = table.get(f, np.empty((0, 7)))
                    b = table.get(f + 1, np.empty((0, 7)))
                    links[f] = neighbors(
                        a[np.isfinite(a[:, 3:5]).all(1)],
                        b[np.isfinite(b[:, 3:5]).all(1)],
                    )
                idx = links[f].get(idx)
                if idx is None:
                    break
        pos = int(
            idx is not None and np.isfinite(points[idx, 5]) and points[idx, 5] > 0
        )
        same = int(idx == int(original[0, 6])) if official and pos else None
        out[k] = (official, pos, int(endframe is not None), ended, same)
    return out


def original_source(record, raw, cells, sha):
    if record["site"] == "York":
        path = raw / record["path"]
        if digest(path) != sha:
            raise ValueError("Native York bytes differ")
        with path.open(encoding="utf-8-sig", newline="") as f:
            next(csv.reader(f))
            reader = csv.DictReader(f)
            header = {k.casefold(): k for k in reader.fieldnames}
            rows = []
            for r in reader:
                frame = int(r["Frame"])
                row = [frame, frame / 10, int(r["Tracking ID"] or -1)]
                row.extend(
                    float(r[header["pixel position " + axis + " (pixels)"]] or "nan")
                    for axis in "xy"
                )
                row.append(float(r["Dry Mass (pg)"] or "nan"))
                rows.append(row)
        return endpoint(np.asarray(rows), cells)
    path = raw / "source_sealed/Utah2022" / record["source_file"]
    if digest(path) != sha:
        raise ValueError("Native Utah bytes differ")
    groups = defaultdict(list)
    for r in cells:
        groups[location(r["field"])].append(r)
    output = {}
    with h5py.File(path) as f:
        tracks = f["tracks"]
        loc = tracks[7]
        for field in groups:
            idx = np.flatnonzero(loc == field)
            lo, hi = idx.min(), idx.max() + 1
            coords = tracks[[0, 1, 2, 3, 4, 8], lo:hi].T
            take = (
                (loc[lo:hi] == field)
                & (coords[:, 5] > 0)
                & np.isfinite(coords[:, 3] + coords[:, 4])
            )
            v = coords[take]
            rows = v[:, [5, 3, 4, 0, 1, 2]]
            output.update(endpoint(rows, groups[field]))
    return output


def run(folder, old, raw, auth):
    receipt = validate(folder, folder / "source_registration.json", auth)
    scored = json.loads((folder / "scores.json").read_text())
    early = list(csv.DictReader((folder / "source/early.csv").open()))
    base = {r["track_id"]: r for r in csv.DictReader((old / "issued.csv").open())}
    ready = [{**base[r["track_id"]], **r} for r in early]
    held = {r["id"]: r for r in csv.DictReader((folder / "source/held.csv").open())}
    registry = json.loads((old / "registry.json").read_text())["records"]
    hashes = json.loads((old / "source_files_sha256.json").read_text())[
        "files_relative_to_analyses"
    ]
    overall = {}
    physical = []
    for source in registry:
        if source["role"] != "test":
            continue
        keys = (
            ("site", "date", "drug", "field")
            if source["site"] == "York"
            else ("site", "date")
        )
        cells = [r for r in ready if all(r[x] == source[x] for x in keys)]
        rel = (
            source["path"]
            if source["site"] == "York"
            else "source_sealed/Utah2022/" + source["source_file"]
        )
        actual = original_source(
            source,
            raw,
            cells,
            hashes[str((raw / rel).relative_to(raw.parent))]["sha256"],
        )
        if set(overall) & set(actual):
            raise ValueError("Original track repeated")
        overall.update(actual)
        physical.append(
            {"study": source["site"], "physical_source": rel, "issued": len(actual)}
        )
    for r in ready:
        official = held[r["id"]]
        real = overall[r["track_id"]]
        saved = tuple(
            int(official[k]) if official[k] else None
            for k in (
                "original",
                "position",
                "field_imaged",
                "after_field_end",
                "same_detection",
            )
        )
        if real != saved:
            raise ValueError(
                f"Native comparison differs for {r['id']}: {real} vs {saved}"
            )
    if len(overall) != len(ready):
        raise ValueError("Incomplete native source")
    with np.load(folder / receipt["forecasts"]) as z:
        names = z["names"].tolist()
        p = z["probs"]
        ids = z["ids"].tolist()
        y = np.array([overall[r["track_id"]][:2] for r in ready])
        index = pd.DataFrame(ready)
        if ids != index.id.tolist():
            raise ValueError("Different receiving order")
        reports = {}
        for site in ("York", "Utah"):
            local = index[index.site == site]
            groups = sorted(local.date.unique())
            reports[site] = {}
            for t, measure in enumerate(("original", "position")):
                losses = (p[:, :, t] - y[None, :, t]) ** 2
                maxgap = 0.0
                for date in groups:
                    experiment = local[local.date == date]
                    by_drug = []
                    for drug in sorted(experiment.drug.unique()):
                        cultures = experiment[experiment.drug == drug]
                        wells = []
                        for well in sorted(cultures.well.unique()):
                            wells.append(
                                losses[:, cultures.index[cultures.well == well]].mean(1)
                            )
                        by_drug.append(np.mean(wells, axis=0))
                    independent = np.mean(by_drug, axis=0)
                    numbers = scored["panels"][site][measure + "/all"]["Brier"][
                        "date_losses"
                    ][date]
                    maxgap = max(
                        maxgap,
                        float(np.max(abs(independent - [numbers[n] for n in names]))),
                    )
                if maxgap > 1e-11:
                    raise ValueError("Independent physical-date losses differ")
                reports[site][measure] = {
                    "dates": len(groups),
                    "methods": len(names),
                    "maximum_date_error_difference": maxgap,
                }
    return {
        "original_physical_cells": len(ready),
        "native_files": physical,
        "seal_sha256": auth,
        "held_sha256": scored["held_sha256"],
        "independent_scores": reports,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("auth")
    print(json.dumps(run(**vars(p.parse_args())), indent=2, sort_keys=True))
