"""Read only registered Brno cell/time pairs from original quantitative phase images and tracking masks."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile

CLOCKS = (0, 10, 20, 30, 40, 80)
STUDIES = ("DU145", "PNT1A", "LNCaP")
THERAPIES = {"bp": "black phosphorus", "do": "doxorubicin", "st": "staurosporine"}


def recording_parts(name):
    m = re.fullmatch(r"(DU145|PNT1A|LNCaP)_(bp|do|st)_([1-7])", name)
    if not m:
        raise ValueError(f"Unknown Brno physical recording: {name}")
    line, therapy, field = m.groups()
    return line, therapy, int(field), "calibration" if therapy == "st" else "test"


def physical_mass(image, mask, labels):
    if (image.shape != mask.shape or not np.isfinite(mask).all() or mask.min()<0
            or not np.array_equal(mask, np.floor(mask))):
        raise ValueError(
            "Mass density and instance masks have different pixel geometry"
        )
    output = {}
    for label in labels:
        # Restrict the calculation to cells permitted at this clock; other cells
        # can already be at a held endpoint while a new track is still an early input.
        pixels = image[mask == label]
        if len(pixels) and np.isfinite(pixels).all():
            output[label] = float(np.sum(pixels, dtype=np.float64) / (2.5464))
    return output


def requested_frames(first, stage):
    allowed = range(5) if stage == "early" else (5,)
    pairs = defaultdict(list)
    for label, origin in first.items():
        for j in allowed:
            pairs[origin + CLOCKS[j]].append((label, j))
    return pairs


def write_csv(path, columns, rows):
    tmp = path.with_suffix(".writing")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def project_files(phase_path, mask_path, name, stage):
    line, treatment, field, role = recording_parts(name)
    if stage == "calibration" and role != "calibration":
        raise ValueError("Calibration may not reveal protected treatment outcomes")
    if stage not in ("early", "calibration", "held"):
        raise ValueError("Unknown observation stage")
    with tifffile.TiffFile(mask_path) as m, tifffile.TiffFile(phase_path) as p:
        if len(m.pages) != len(p.pages) or not len(m.pages):
            raise ValueError("Native frame count mismatch")
        if m.pages[0].shape != p.pages[0].shape or len(p.pages[0].shape) != 2:
            raise ValueError("Unsupported original TIFF stack geometry")
        first = {}
        for i, page in enumerate(m.pages):
            for label in np.unique(page.asarray()):
                if label > 0:
                    first.setdefault(int(label), i)
        pairs = requested_frames(first, stage)
        values = defaultdict(dict)
        for i, roster in sorted(pairs.items()):
            if i >= len(p.pages):
                continue
            image = p.pages[i].asarray()
            mask = m.pages[i].asarray()
            measured = physical_mass(image, mask, [k for k, _ in roster])
            for label, clock in roster:
                if label in measured:
                    values[label][clock] = measured[label]
        frames = len(p.pages)
    rows = []
    reasons = defaultdict(int)
    for label, origin in sorted(first.items()):
        track = "Brno/" + name + "/" + str(label)
        if stage == "early":
            obs = values.get(label, {})
            if len(obs) != 5 or min(obs.values()) <= 0:
                reasons["incomplete_or_nonpositive_early"] += 1
                continue
            row = {
                "track_id": track,
                "site": "Brno",
                "line": line,
                "acquisition": line + "_" + treatment,
                "well": name,
                "lineage": track,
                "arm": THERAPIES[treatment],
                "role": role,
                "origin_frame": origin,
                "native_cell_id": label,
            }
            row.update({f"time{j}": CLOCKS[j] * 3 / 60 for j in range(5)})
            row.update({f"mass{j}": obs[j] for j in range(5)})
        else:
            observed = values.get(label, {}).get(5)
            row = {
                "track_id": track,
                "mass_at_4h": observed
                if observed is not None and observed > 0
                else None,
            }
        rows.append(row)
    report = {
        "native_frames": frames,
        "unique_positive_masks": len(first),
        "issued": len(rows),
        "exclusions": dict(reasons),
        "experimental_unit": line + "_" + treatment,
        "source_field": field,
        "stage": stage,
    }
    return rows, report


def read_recording(root, name, stage):
    line, _, _, role = recording_parts(name)
    if stage == "held":
        release = json.loads((root.parent / "joint_seal.json").read_text())
        banks = release["forecast_banks_sha256"]
        if not {"York", "Brno"}.issubset(banks):
            raise ValueError("Both numerical laboratory forecasts must be sealed")
        for site, (filename, expected) in banks.items():
            with (root.parent / filename).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Changed prospective forecast bank for " + site)
    archive = root / "source" / f"QPI_annotated_timelapse_{line}.zip"
    receipt = archive.with_suffix(".sha256")
    if not receipt.is_file():
        raise ValueError("Published archive checksum has not been verified")
    output = root / "projected" / stage
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix="physical-field.") as workspace:
        temporary = Path(workspace)
        with zipfile.ZipFile(archive) as z:
            for prefix in ("QPI", "mask"):
                filename = f"{prefix}_{name}.tif"
                with (
                    z.open(filename) as src,
                    (temporary / (prefix + ".tif")).open("wb") as target,
                ):
                    shutil.copyfileobj(src, target, 4 * 1024**2)
        rows, info = project_files(
            temporary / "QPI.tif", temporary / "mask.tif", name, stage
        )
    fields = (
        [
            "track_id",
            "site",
            "line",
            "acquisition",
            "well",
            "lineage",
            "arm",
            "role",
            "origin_frame",
            "native_cell_id",
            *[f"time{j}" for j in range(5)],
            *[f"mass{j}" for j in range(5)],
        ]
        if stage == "early"
        else ["track_id", "mass_at_4h"]
    )
    write_csv(output / (name + ".csv"), fields, rows)
    info["archive_sha256"] = receipt.read_text().strip()
    info["role"] = role
    (output / (name + ".json")).write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("recording")
    parser.add_argument("stage", choices=["early", "calibration", "held"])
    args = parser.parse_args()
    read_recording(args.root, args.recording, args.stage)
