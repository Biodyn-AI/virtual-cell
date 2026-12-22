"""Verify Bern's archived physical time grid using field identity and clocks only."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def field_clocks(lines, design, minutes_per_frame):
    table = csv.reader(lines)
    header = next(table)
    position = header.index("Image_Metadata_Site")
    time = header.index("Image_Metadata_T")
    well = (
        header.index("Image_Metadata_Well") if "Image_Metadata_Well" in header else None
    )
    positions = defaultdict(set)
    for row in design:
        positions[row["Position"]].add(row["Well"])
    if well is None and any(len(wells) != 1 for wells in positions.values()):
        raise ValueError("Well is ambiguous without its original measurement column")
    key_names = [header[i] for i in [well, position, time] if i is not None]
    counts = Counter()
    bounds = {}
    clocks = {0, 35, 70}
    for row in table:
        field = row[position]
        candidates = positions.get(field)
        if not candidates or (well is not None and row[well] not in candidates):
            raise ValueError("Observation belongs to an unregistered well or field")
        key = (row[well] if well is not None else next(iter(candidates)), field)
        frame = int(row[time])
        first, last = bounds.get(key, (frame, frame))
        bounds[key] = (min(first, frame), max(last, frame))
        minute = frame * minutes_per_frame
        if minute in clocks:
            counts[key, int(minute)] += 1
    fields = [
        {
            "well": w,
            "field": f,
            "first_frame": first,
            "last_frame": last,
            "native_clock_rows": {str(t): counts[(w, f), t] for t in sorted(clocks)},
        }
        for (w, f), (first, last) in sorted(bounds.items())
    ]
    return fields, key_names


def verify(archive, reference):
    with archive.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != reference[archive.name]:
        raise ValueError("Physical archive differs from the original release")
    with zipfile.ZipFile(archive) as source:
        native = [
            n for n in source.namelist() if "/input-data/" in n and "__MACOSX" not in n
        ]
        (design_file,) = [n for n in native if n.endswith("experimentDescription.csv")]
        (table_file,) = [
            n for n in native if n.endswith(".csv.gz") and "objNuclei" in n
        ]
        with (
            source.open(design_file) as member,
            io.TextIOWrapper(member, newline="") as stream,
        ):
            first = stream.readline()
            delimiter = ";" if ";" in first else ","
            header = next(csv.reader([first], delimiter=delimiter))
            conditions = list(
                csv.DictReader(stream, fieldnames=header, delimiter=delimiter)
            )
            (frequency,) = [
                k for k in header if "frequenc" in k.lower() or "interval" in k.lower()
            ]
            (step,) = {float(row[frequency]) for row in conditions}
        with (
            source.open(table_file) as member,
            gzip.open(member, "rt", newline="") as stream,
        ):
            names = next(csv.reader(stream))
        required = {
            f"{area}_Intensity_MeanIntensity_im{reporter}"
            for area in ("objNuclei", "objCytoRing")
            for reporter in ("FOX", "KTR")
        }
        required.update(("objNuclei_Location_Center_X", "objNuclei_Location_Center_Y"))
        with (
            source.open(table_file) as member,
            gzip.open(member, "rt", newline="") as stream,
        ):
            fields, keys = field_clocks(stream, conditions, step)
    return dict(
        source=archive.name,
        sha256=sha,
        original_table=table_file,
        metadata_columns_read=keys,
        native_columns=names,
        paired_source_headers_present=required.issubset(names),
        frequency_minutes=step,
        conditions=conditions,
        field_clocks=fields,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("archives", type=Path, nargs="+")
    opt = cli.parse_args()
    meta = opt.study / "metadata"
    reference = {
        row["filename"]: row["content_details"]["sha256_hash"]
        for row in json.loads((meta / "bern_native_archives.json").read_text())
    }
    for path in opt.archives:
        report = verify(path, reference)
        destination = meta / ("bern_physical_clocks_" + path.stem + ".json")
        if destination.exists() and json.loads(destination.read_text()) != report:
            raise ValueError("A previous physical clock projection differs")
        if not destination.exists():
            destination.write_text(json.dumps(report, indent=2) + "\n")
        print(
            path.name,
            len(report["field_clocks"]),
            "fields",
            report["frequency_minutes"],
            "minutes",
            flush=True,
        )
