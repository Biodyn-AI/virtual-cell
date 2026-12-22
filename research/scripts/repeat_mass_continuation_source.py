"""Project native, cutoff-limited optical histories and separately authorized 12-hour labels."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from repeat_dry_mass_archive_audit import audit_original
from repeat_dry_mass_source import digest
from repeat_dry_mass_utah_release import reciprocal_links
from repeat_morphology_mass_endpoint_review import nearest
from repeat_morphology_mass_physical import native_chunks
from repeat_morphology_mass_prefix_review import location


def finite(values, i, positive=False):
    if i is None:
        return None
    a = values[i]
    if isinstance(a, np.void):
        a = np.frombuffer(a, dtype="<f8")[0]
    if isinstance(a, str) and not a.strip():
        return None
    v = float(a)
    return v if np.isfinite(v) and (not positive or v > 0) else None


class Field:
    def __init__(self, frame, hours, ids, pixels, microns, mass, area, area_scale=1.0):
        self.frame = frame
        self.hours = hours
        self.ids = ids
        self.pixels = pixels
        self.microns = microns
        self.mass = mass
        self.area = area
        self.area_scale = area_scale
        self.frames = {int(t): np.flatnonzero(frame == t) for t in np.unique(frame)}
        self.times = np.asarray([hours[rr[0]] for rr in self.frames.values()])
        self.ordered = np.asarray(list(self.frames))
        self.transitions = {}
        self.tracks = {}
        self.trees = {}

    def cell(self, identity):
        if identity not in self.tracks:
            self.tracks[identity] = np.flatnonzero(self.ids == identity)
        return self.tracks[identity]

    def links(self, frame):
        if frame not in self.transitions:
            a = self.frames.get(frame, [])
            b = self.frames.get(frame + 1, [])
            before = np.asarray(
                [i for i in a if np.isfinite(self.pixels[i]).all()], int
            )
            after = np.asarray([i for i in b if np.isfinite(self.pixels[i]).all()], int)
            pairs = reciprocal_links(self.pixels[before], self.pixels[after])
            self.transitions[frame] = {
                int(before[s]): int(after[t]) for s, t in pairs.items()
            }
        return self.transitions[frame]

    def neighbor_stats(self, idx):
        frame = int(self.frame[idx])
        xy = self.microns[idx]
        if not np.isfinite(xy).all():
            return None, None
        if frame not in self.trees:
            group = self.microns[self.frames[frame]]
            valid = group[np.isfinite(group).all(1)]
            self.trees[frame] = cKDTree(valid)
        tree = self.trees[frame]
        closest = tree.query(xy, k=2)[0][-1]
        return (None if not np.isfinite(closest) else float(closest)), int(
            len(tree.query_ball_point(xy, 40)) - 1
        )

    def native(self, candidates, site, frame, hour):
        if site == "York":
            chosen = candidates[self.frame[candidates] == frame]
            return int(chosen[0]) if len(chosen) == 1 else None
        j = nearest(self.hours[candidates], hour)
        return None if j is None else int(candidates[j])


def window(field, cell, landmark, labels):
    site = cell["site"]
    origin_frame = int(cell["origin_frame"])
    origin = float(cell["origin_hours"])
    track = field.cell(int(cell["native_id"]))
    find = lambda run, age: field.native(
        run, site, origin_frame + int(round(10 * age)), origin + age
    )
    now = find(track, landmark)
    if now is None or finite(field.mass, now, True) is None:
        return None
    current = int(field.frame[now])
    decision = float(field.hours[now])
    available = track[field.frame[track] <= current]
    row = {
        k: cell[k]
        for k in ("track_id", "site", "date", "drug", "dose_uM", "well", "field")
    }
    row.update(
        id=f"{cell['track_id']}/landmark_{landmark}",
        landmark=landmark,
        decision_hours=decision,
        decision_frame=current,
    )
    if labels:
        age = landmark + 4
        endpoint = find(track, age)
        index = None
        if site == "York":
            target_frame = origin_frame + int(round(10 * age))
            target = target_frame if target_frame in field.frames else None
        else:
            ti = nearest(field.times, origin + age)
            target = None if ti is None else int(field.ordered[ti])
        if target is not None:
            index = now
            for frame in range(current, target):
                index = field.links(frame).get(index)
                if index is None:
                    break
        original = int(finite(field.mass, endpoint, True) is not None)
        position = int(finite(field.mass, index, True) is not None)
        beyond = (
            origin_frame + int(round(10 * age)) > field.ordered[-1]
            if site == "York"
            else origin + age > field.times.max() + 1 / 6 + 1e-8
        )
        return {
            "id": row["id"],
            "original": original,
            "position": position,
            "field_imaged": int(target is not None),
            "after_field_end": int(beyond),
            "same_detection": int(index == endpoint) if original and position else None,
        }
    for i, offset in enumerate((-2.0, -1.5, -1.0, -0.5, 0.0)):
        idx = find(available, landmark + offset)
        row[f"time{i}"] = None if idx is None else float(field.hours[idx] - decision)
        row[f"mass{i}"] = finite(field.mass, idx, True)
        area = finite(field.area, idx, True)
        row[f"area{i}"] = None if area is None else area * field.area_scale
        for j, axis in enumerate("xy"):
            row[f"{axis}{i}"] = finite(field.microns[:, j], idx)
    row["nearest_um"], row["neighbors_40um"] = field.neighbor_stats(now)
    # Use only transitions that finish no later than the focal cell's decision.
    checked = []
    for previous in range(current - 5, current):
        a = available[field.frame[available] == previous]
        b = available[field.frame[available] == previous + 1]
        if len(a) == 1 and len(b) == 1:
            checked.append(field.links(previous).get(int(a[0])) == int(b[0]))
    row["recent_link_checks"] = len(checked)
    row["recent_matching_fraction"] = float(np.mean(checked)) if checked else None
    return row


def project_field(field, cells, role, mode):
    out = []
    for cell in cells:
        ages = (2, 4, 6, 8) if role == "calibration" else (8,)
        for age in ages:
            prefix = window(field, cell, age, False)
            if prefix is None:
                continue
            if mode == "held":
                out.append(window(field, cell, age, True))
            elif role == "calibration":
                out.append({**prefix, **window(field, cell, age, True)})
            else:
                out.append(prefix)
    return out


def york(study, cells, mode):
    with io.BytesIO() as raw:
        job = study["job"]
        audit_original(job, {(job[0], Path(job[3]).stem): study}, copy_to=raw)
        raw.seek(0)
        stream = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        next(csv.reader(stream))
        table = list(csv.DictReader(stream))
    keys = {k.casefold(): k for k in table[0]}
    column = lambda k: [r[keys[k.casefold()]] for r in table]

    def numbers(k, missing=np.nan):
        return np.asarray([float(s) if s.strip() else missing for s in column(k)])

    frame = numbers("Frame").astype(int)
    ids = numbers("Tracking ID", -1).astype(int)
    pixels = np.column_stack(
        [numbers("Pixel Position " + ax + " (pixels)") for ax in "XY"]
    )
    micro = np.column_stack([numbers("Position " + ax + " (µm)") for ax in "XY"])
    # The complete native source is authenticated before projection. Mass and area stay
    # as original strings until a permitted focal-row read requests them.
    field = Field(
        frame,
        frame / 10,
        ids,
        pixels,
        micro,
        column("Dry Mass (pg)"),
        column("Area (µm²)"),
    )
    return project_field(field, cells, study["role"], mode)


def utah(root, study, cells, mode):
    roster = defaultdict(list)
    for r in cells:
        roster[location(r["field"])].append(r)
    layout = json.load(
        gzip.open(root / (Path(study["source_file"]).stem + ".json.gz"), "rt")
    )
    out = []
    current = None
    blocks = []

    def append(blocks, place):
        geom = np.concatenate([b[0] for b in blocks])
        mass = np.concatenate([b[1] for b in blocks])
        area = np.concatenate([b[2] for b in blocks])
        frame, hours, ids, x, y = geom.T
        xy = np.c_[x, y]
        f = Field(
            frame.astype(int), hours, ids.astype(int), xy, xy * 0.5, mass, area, 0.25
        )
        out.extend(project_field(f, roster[place], study["role"], mode))

    for block in native_chunks(study["url"], layout, study["source_md5"]):
        keep = np.flatnonzero(
            np.isin(block[7], list(roster))
            & (block[8] > 0)
            & np.isfinite(block[3] + block[4])
        )
        for place in np.unique(block[7, keep]).astype(int):
            if current is not None and current != place:
                if current > place:
                    raise ValueError("Physical fields out of order")
                append(blocks, current)
                blocks = []
            current = place
            ix = keep[block[7, keep] == place]
            blocks.append(
                (
                    block[np.ix_([8, 3, 4, 0, 1], ix)].T,
                    block[2, ix].view("V8"),
                    block[5, ix].view("V8"),
                )
            )
    if current is not None:
        append(blocks, current)
    return out


def original(
    root, registration, expected, role, job, mode, score=None, authorized=None
):
    if digest(registration) != expected:
        raise ValueError("Unknown source registration")
    register = json.loads(registration.read_text())
    files = register["files"]
    for name in ("registry.json", "issued.csv"):
        matches = [h for path, h in files.items() if path.endswith("/" + name)]
        if matches != [digest(root / name)]:
            raise ValueError("Physical source roster differs")
    if mode == "held":
        from repeat_mass_continuation_seal import validate

        if role != "test" or not score:
            raise ValueError("Invalid receiving role")
        validate(score, registration, authorized)
    with (root / "issued.csv").open() as f:
        roster = [r for r in csv.DictReader(f) if r["role"] == role]
    outputs = []
    for study in json.loads((root / "registry.json").read_text())["records"]:
        if study["role"] != role or study.get("source_file", study["site"]) != job:
            continue
        keys = (
            ("site", "date", "field", "drug")
            if study["site"] == "York"
            else ("site", "date")
        )
        cells = [r for r in roster if all(r[k] == study[k] for k in keys)]
        outputs.extend(
            york(study, cells, mode)
            if study["site"] == "York"
            else utah(root, study, cells, mode)
        )
    if not outputs or len({r["id"] for r in outputs}) != len(outputs):
        raise ValueError("Absent or repeated original optical decision")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("expected")
    parser.add_argument("role", choices=("calibration", "test"))
    parser.add_argument("job")
    parser.add_argument("mode", choices=("early", "held"))
    parser.add_argument("--score", type=Path)
    parser.add_argument("--authorized")
    print(json.dumps(original(**vars(parser.parse_args())), allow_nan=False))
