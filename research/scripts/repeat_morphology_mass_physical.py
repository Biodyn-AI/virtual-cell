"""Reconstruct selected original cellular measurements without opening an unissued late mass."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import struct
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from repeat_dry_mass_archive_audit import audit_original
from repeat_dry_mass_utah import named_well
from repeat_morphology_mass_source import (
    HOURS,
    LIMIT,
    hash_id,
    landmarks,
    selected,
    stage_row,
)

YORK_CHANNELS = ("Dry Mass (pg)", "Area (µm²)", "Position X (µm)", "Position Y (µm)")


def york_rows(stream):
    next(csv.reader(stream))
    return csv.DictReader(stream)


def york_early(stream, info):
    origins = {}
    history = defaultdict(dict)
    for row in york_rows(stream):
        cell = row["Tracking ID"].strip()
        if not cell:
            continue
        frame = int(row["Frame"])
        # PhaseFocus files may group by tracking ID. Each cell's own frames must
        # be in order even when other cells are interleaved.
        first = origins.setdefault(cell, frame)
        if frame < first:
            raise ValueError("York cell observation predates its first frame")
        delta = frame - first
        if delta in (0, 5, 10, 15, 20):
            if delta in history[cell]:
                raise ValueError("Duplicate York physical landmark")
            history[cell][delta] = tuple(
                float(row[k].strip() or "nan") for k in YORK_CHANNELS
            )
    out = []
    for cell, readings in history.items():
        if len(readings) != 5:
            continue
        metadata = {
            k: info[k]
            for k in ("site", "date", "well", "field", "drug", "dose_uM", "role")
        }
        metadata["track_id"] = "/".join(
            [info["acquisition"], info["line"], info["field"], cell]
        )
        r = stage_row(
            metadata,
            cell,
            origins[cell],
            origins[cell] / 10,
            HOURS,
            [readings[f] for f in (0, 5, 10, 15, 20)],
        )
        if r is not None:
            out.append(r)
    return out


def york_late(stream, issued):
    picks = {(r["native_id"], int(r["origin_frame"]) + 80): r for r in issued}
    observed = {}
    frames = set()
    for row in york_rows(stream):
        frame = int(row["Frame"])
        frames.add(frame)
        key = row["Tracking ID"].strip(), frame
        if key in picks:
            if key in observed:
                raise ValueError("Duplicate York physical endpoint")
            value = float(row["Dry Mass (pg)"].strip() or "nan")
            observed[key] = value if math.isfinite(value) and value > 0 else None
    return [
        {
            "track_id": r["track_id"],
            "mass8": observed.get(k),
            "field_imaged": int(k[1] in frames),
            "after_field_end": int(k[1] > max(frames)),
        }
        for k, r in picks.items()
    ]


def york_source(registry, mode, issued=None):
    rows = []
    for info in registry["records"]:
        if info["site"] != "York" or (mode != "early" and info["role"] != mode):
            continue
        with io.BytesIO() as raw:
            job = info["job"]
            audit_original(job, {(job[0], Path(job[3]).stem): info}, copy_to=raw)
            raw.seek(0)
            original = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
            if mode == "early":
                rows.extend(york_early(original, info))
            else:
                group = [
                    r
                    for r in issued
                    if r["site"] == "York"
                    and r["date"] == info["date"]
                    and r["field"] == info["field"]
                    and r["drug"] == info["drug"]
                ]
                if group:
                    rows.extend(york_late(original, group))
    if mode == "early":
        kept, totals = selected(rows)
        return {"rows": kept, "wells": totals}
    return {"late": rows}


def native_chunks(source, layout, source_md5):
    cursor = 0
    signature = hashlib.md5()
    with urlopen(source, timeout=120) as response:
        for i, (offset, size) in enumerate(layout["offsets"]):
            if offset < cursor:
                raise ValueError("Decreasing native storage offsets")
            remaining = offset - cursor
            while remaining:
                chunk = response.read(min(remaining, 2**20))
                if not chunk:
                    raise ValueError("Truncated original before HDF5 chunk")
                signature.update(chunk)
                remaining -= len(chunk)
            blob = response.read(size)
            if len(blob) != size:
                raise ValueError("Truncated HDF5 block")
            signature.update(blob)
            cursor = offset + size
            width = layout["width"]
            raw = zlib.decompress(blob)
            native = np.frombuffer(raw, dtype="<f8").reshape(12, width)
            yield native[:, : min(width, layout["rows"] - i * width)]
        for tail in iter(lambda: response.read(2**20), b""):
            signature.update(tail)
    if signature.hexdigest() != source_md5:
        raise ValueError("Full original Utah file differs from its publisher checksum")


def utah_field(info, location, records, native_clocks, mode, issued):
    if not records:
        return []
    well, field = named_well(location)
    rows = []
    epoch = f"Utah/{info['date']}/panel_{info['panel']}/run_{info['run']}"
    expected = (
        {int(r["native_id"]): r for r in issued if r["field"] == field}
        if mode != "early"
        else {}
    )
    field_times = np.array(sorted(native_clocks))
    for cell, recordings in records.items():
        if mode != "early" and cell not in expected:
            continue
        recordings.sort(key=lambda r: r[0])
        times = np.asarray([r[0] for r in recordings])
        relative = times - times[0]
        if mode != "early":
            row = expected.pop(cell)
            if (
                int(row["origin_frame"]) != recordings[0][1]
                or abs(float(row["origin_hours"]) - times[0]) > 1e-8
            ):
                raise ValueError("Utah physical time origin changed")
            target = landmarks(relative, 20, [8])
            extension = landmarks(field_times - times[0], 20, [8])
            mass = (
                struct.unpack("<d", recordings[target[0]][3][16:24])[0]
                if target is not None
                else None
            )
            if mass is not None and (not math.isfinite(mass) or mass <= 0):
                mass = None
            rows.append(
                {
                    "track_id": row["track_id"],
                    "mass8": mass,
                    "field_imaged": int(extension is not None),
                    "after_field_end": int(
                        times[0] + 8 > field_times[-1] + 1 / 6 + 1e-8
                    ),
                }
            )
            continue
        indices = landmarks(relative, 20, HOURS)
        if indices is None:
            continue
        values = []
        for i in indices:
            x, y, mass, area = struct.unpack("<4d", recordings[i][3])
            values.append((mass, area * 0.25, x * 0.5, y * 0.5))
        doses = {recordings[i][2] for i in indices}
        if len(doses) != 1:
            raise ValueError(
                "Treatment concentration changed over early Utah observations"
            )
        metadata = {
            "track_id": f"{epoch}/{field}/{cell}",
            "site": "Utah",
            "field": field,
            "well": well,
            "date": info["date"],
            "drug": info["drug"],
            "dose_uM": doses.pop(),
            "role": info["role"],
        }
        r = stage_row(
            metadata,
            str(cell),
            recordings[0][1],
            float(times[0]),
            relative[indices].tolist(),
            values,
        )
        if r is not None:
            rows.append(r)
    if expected:
        raise ValueError(
            "An enrolled Utah track disappeared from the original full acquisition"
        )
    return rows


def utah_source(info, layout, mode, issued=None):
    if layout["file"] != info["source_file"]:
        raise ValueError("Utah compressed layout belongs to another plate")
    issued = issued or []
    if mode != "early":
        if info["role"] != mode:
            raise ValueError("Wrong original physical plate role")
        issued = [
            r for r in issued if r["site"] == "Utah" and r["date"] == info["date"]
        ]
    cells = defaultdict(list)
    field_clocks = set()
    last_loc = None
    totals = Counter()
    retained = defaultdict(list)
    out = []

    def finish(location):
        projected = utah_field(info, location, cells, field_clocks, mode, issued)
        if mode != "early":
            out.extend(projected)
        elif projected:
            well = projected[0]["well"]
            totals[well] += len(projected)
            retained[well] = sorted(
                retained[well] + projected, key=lambda r: hash_id(r["track_id"])
            )[:LIMIT]
        cells.clear()
        field_clocks.clear()

    for native in native_chunks(info["url"], layout, info["source_md5"]):
        # Column slices for masses and coordinates remain opaque byte strings
        # until an authorized physical row wins the native-clock selection.
        select = np.flatnonzero(
            (native[10] == info["native_drug_id"])
            & (native[11] > 0)
            & (native[8] > 0)
            & (native[4] > 0)
            & np.isfinite(native[3])
        )
        if not len(select):
            continue
        coords = [native[i].view("V8") for i in (0, 1, 2, 5)]
        for j in select:
            loc = int(native[7, j])
            if last_loc != loc:
                if last_loc is not None:
                    if loc < last_loc:
                        raise ValueError("Native physical locations unordered")
                    finish(last_loc)
                last_loc = loc
            t = float(native[3, j])
            field_clocks.add(t)
            code = b"".join(v[j].tobytes() for v in coords)
            cells[int(native[4, j])].append(
                (t, int(native[8, j]), float(native[11, j]), code)
            )
    if last_loc is not None:
        finish(last_loc)
    if mode != "early":
        if {r["track_id"] for r in out} != {r["track_id"] for r in issued}:
            raise ValueError("Utah released roster differs")
        return {"late": out}
    return {
        "rows": [row for g in retained.values() for row in g],
        "wells": [
            {
                "site": "Utah",
                "date": info["date"],
                "well": w,
                "eligible": n,
                "issued": len(retained[w]),
            }
            for w, n in sorted(totals.items())
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("registry", type=Path)
    p.add_argument("site", choices=("York", "Utah"))
    p.add_argument("mode", choices=("early", "calibration", "held"))
    p.add_argument("--layout", type=Path)
    p.add_argument("--issued", type=Path)
    p.add_argument("--enrollment", type=Path)
    p.add_argument("--seal", type=Path)
    p.add_argument("--authorized-sha")
    p.add_argument("--extension-seal", type=Path)
    p.add_argument("--extension-sha")
    a = p.parse_args()
    reg = json.loads(a.registry.read_text())
    issued = None
    if a.mode != "early":
        if a.issued is None:
            raise ValueError("Numerical endpoint must join a frozen issued roster")
        from repeat_morphology_mass_gate import authorized_enrollment

        authorized_enrollment(a.registry, a.issued, a.enrollment)
        if a.mode == "held":
            from repeat_morphology_mass_extension import verify
            from repeat_morphology_mass_gate import validate

            validate(a.seal, a.registry, a.issued, a.authorized_sha)
            verify(a.extension_seal, a.seal, a.issued, a.extension_sha)
        with a.issued.open() as f:
            issued = list(csv.DictReader(f))
    mode = "test" if a.mode == "held" else a.mode
    if a.site == "York":
        output = york_source(reg, mode, issued)
    else:
        with gzip.open(a.layout, "rt") as f:
            layout = json.load(f)
        info = next(r for r in reg["records"] if r.get("source_file") == layout["file"])
        output = utah_source(info, layout, mode, issued)
    print(json.dumps(output, separators=(",", ":"), allow_nan=False))
