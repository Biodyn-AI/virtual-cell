"""Prepare strictly time-limited, original-ROI forecasts and later evaluate tracked ERK."""

import argparse
import csv
import gzip
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


DATES = ("2018-11-29", "2019-10-25", "2020-01-20", "2020-02-11")


def design(first, issue):
    keys = sorted(issue)
    if not first or not keys:
        raise ValueError("Missing complete reporter observations in an early field")
    initial = np.asarray([v[:2] for v in first.values()])
    current = np.asarray([issue[k][:2] for k in keys])
    levels = np.r_[np.median(initial, axis=0), np.median(current, axis=0)]
    return keys, np.column_stack((current, np.tile(levels, (len(current), 1))))


def linked_outcomes(keys, issue, end):
    old = Counter(v[2] for v in issue.values())
    later = Counter(v[2] for v in end.values())
    by_label = {v[2]: v[0] for v in end.values()}
    return np.array([
        by_label.get(issue[k][2], np.nan)
        if issue[k][2].lower() not in ("nan", "0", "", "-1")
        and old[issue[k][2]] == 1 and later[issue[k][2]] == 1 else np.nan
        for k in keys
    ])


def signal(nuclear, cytoplasm):
    if nuclear in ("", "NA") or cytoplasm in ("", "NA"):
        return np.nan
    n, c = float(nuclear), float(cytoplasm)
    return np.log2(c / n) if n > 0 and c > 0 and np.isfinite([c, n]).all() else np.nan


def put(frame, key, values, is_outcome):
    # Bern can record several tracked labels at a missing segmentation,
    # all with ObjectNumber zero and no measured reporter intensity.
    if key == "0":
        if np.isfinite(values[:2]).any():
            raise ValueError("A zero object identifier has a measured reporter")
        return
    if key in frame:
        raise ValueError("Duplicated measured object within a physical frame")
    if is_outcome or np.isfinite(values[:2]).all():
        frame[key] = values


def amsterdam(root, times):
    source = root / "sources/Amsterdam/original_example"
    register = json.loads((source / "source_registration.json").read_text())
    sampled = {1 + int(t / 4.5): t for t in times}
    nuclei = {}
    frames = defaultdict(dict)
    for tissue in ("Nuclei", "Cytoplasm"):
        name = f"CP_Output/{tissue}.csv"
        path = source / name
        if digest(path) != register["members"][name]["archive_sha256"]:
            raise ValueError("Amsterdam physical source changed")
        with path.open(newline="") as stream:
            table = csv.reader(stream)
            header = next(table)
            time = header.index("ImageNumber")
            identity = header.index("ObjectNumber" if tissue == "Nuclei" else "Parent_Nuclei")
            label = header.index("TrackObjects_Label_3")
            green, cyan = [header.index("Intensity_MeanIntensity_KTR_" + channel)
                           for channel in ("Green", "Cyan")]
            for row in table:
                minute = sampled.get(int(row[time]))
                if minute is None or row[identity] == "0":
                    continue
                key = minute, row[identity]
                if tissue == "Nuclei":
                    if key in nuclei:
                        raise ValueError("Repeated Amsterdam nucleus")
                    nuclei[key] = row[label], row[green], row[cyan] if minute < 90 else None
                else:
                    track, ng, nc = nuclei[key]
                    erk = signal(ng, row[green])
                    companion = signal(nc, row[cyan]) if minute < 90 else np.nan
                    put(frames[minute], key[1], (erk, companion, track), minute == 90)
    return {"Amsterdam/tutorial/field1": frames}


def bern(root, date, times):
    title = date + "_MCF10A-WT"
    registration = root / "metadata" / ("bern_physical_clocks_" + title + ".json")
    cert = json.loads(registration.read_text())
    path = root / "sources/Bern/data" / (title + ".zip")
    if digest(path) != cert["sha256"]:
        raise ValueError("Bern physical source changed")
    positions = defaultdict(set)
    for condition in cert["conditions"]:
        positions[condition["Position"]].add(condition["Well"])
    frames = defaultdict(lambda: defaultdict(dict))
    with zipfile.ZipFile(path) as archive, archive.open(cert["original_table"]) as member:
        with gzip.open(member, "rt", newline="") as stream:
            table = csv.reader(stream)
            header = next(table)
            time, pos, obj, track = [header.index(k) for k in ("Image_Metadata_T", "Image_Metadata_Site", "ObjectNumber", "track_id")]
            w = header.index("Image_Metadata_Well") if "Image_Metadata_Well" in header else None
            if w is None and any(len(v) != 1 for v in positions.values()):
                raise ValueError("Ambiguous Bern well")
            reporters = [
                (header.index("objNuclei_Intensity_MeanIntensity_im" + reporter),
                 header.index("objCytoRing_Intensity_MeanIntensity_im" + reporter))
                for reporter in ("KTR", "FOX")
            ]
            sampled = {int(t / cert["frequency_minutes"]): t for t in times}
            for row in table:
                minute = sampled.get(int(row[time]))
                if minute is None:
                    continue
                well = row[w] if w is not None else next(iter(positions[row[pos]]))
                if well not in positions[row[pos]]:
                    raise ValueError("Unknown well/position")
                field = "/".join(("Bern", date, well, row[pos]))
                n, c = reporters[0]
                erk = signal(row[n], row[c])
                n, c = reporters[1]
                companion = signal(row[n], row[c]) if minute < 90 else np.nan
                put(frames[field][minute], row[obj], (erk, companion, row[track]), minute == 90)
    return frames


def sources(root, times):
    yield from amsterdam(root, times).items()
    for date in DATES:
        yield from bern(root, date, times).items()


def prepare(root):
    stage = root / "original45"
    row_ids, groups, matrices = [], [], []
    for field, frames in sources(root, {0, 45}):
        keys, x = design(frames[0], frames[45])
        row_ids.extend(field + "/" + key for key in keys)
        groups.extend([field] * len(keys))
        matrices.append(x)
    target = stage / "query_early.npz"
    save_npz(target, dict(ids=np.array(row_ids), fields=np.array(groups), x=np.vstack(matrices)))
    save_json(stage / "query_early.json", dict(
        plan=digest(stage / "frozen_plan.md"), packet=digest(target),
        physical_fields=dict(Counter(groups)), estimates_at_minutes=[0, 45],
        code=digest(Path(__file__)),
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    prepare(args.root)
