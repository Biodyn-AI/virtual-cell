"""Re-read physical counts through independent, clock-redacted source paths."""

import argparse
import csv
import hashlib
import io
import json
import re
import struct
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from xml.sax import handler, parse

from scipy.io import loadmat


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def redacted_original(path, hours):
    """Mask every numerical MAT field before SciPy loading, except enrolled nuclear count clocks."""
    original = path.read_bytes()
    tag, size = struct.unpack_from("<II", original, 128)
    if tag != 15:
        raise ValueError("Original compressed assay encoding changed")
    payload = bytearray(zlib.decompress(original[136 : 136 + size]))
    dims = struct.pack("<IIii", 5, 8, 25, 60)
    start = [v.start() for v in re.finditer(re.escape(dims), payload)]
    if len(start) != 12:
        raise ValueError("Original 3 runs × 2 readouts × 2 summary matrices changed")
    for n, i in enumerate(start):
        if struct.unpack_from("<IIII", payload, i + 16) != (1, 0, 9, 12000):
            raise ValueError("Original MAT count structure changed")
        base = i + 32
        for cond in range(60):
            for clock in range(25):
                if n % 4 == 2 and clock * 3 in hours:
                    continue
                offset = base + 8 * (cond * 25 + clock)
                payload[offset : offset + 8] = b"\x00" * 8
    encoded = zlib.compress(payload)
    redacted = original[:128] + struct.pack("<II", 15, len(encoded)) + encoded
    root = loadmat(io.BytesIO(redacted), simplify_cells=True)["data_count"]
    if root["time"].tolist() != list(range(0, 73, 3)):
        raise ValueError("Unexpected Nyman physical clocks")
    counts = {}
    for i in range(1, 4):
        values = root[f"rep{i}"]["cell_growth"]["mean"]
        for hour in hours:
            for j, n in enumerate(values[hour // 3], start=1):
                counts[
                    "Nyman",
                    "A2058-original",
                    f"original-rep{i}",
                    f"condition-{j}",
                    hour,
                ] = float(n)
    return counts


class ValidationClock(handler.ContentHandler):
    """Stream source cells, checking the clock before interpreting its outcome cell."""

    def __init__(self, hours, strings):
        self.hours = hours
        self.strings = strings
        self.counts = {}
        self.column = ""
        self.encoding = ""
        self.buffer = None
        self.values = {}

    def startElement(self, name, attrs):
        if name == "row":
            self.values = {}
        if name == "c":
            self.column = re.sub(r"\d", "", attrs.get("r", ""))
            self.encoding = attrs.get("t", "")
        if (
            name in ("v", "t")
            and self.column in ("B", "C", "D", "E")
            and (self.column == "B" or self.values.get("B") in self.hours)
        ):
            self.buffer = []

    def characters(self, content):
        if self.buffer is not None:
            self.buffer.append(content)

    def endElement(self, name):
        if name in ("v", "t") and self.buffer is not None:
            v = "".join(self.buffer)
            self.buffer = None
            if self.encoding == "s":
                v = self.strings[int(v)]
            if self.column == "B":
                v = float(v) if v != "elapsed" else None
            self.values[self.column] = v
        if name == "row" and self.values.get("B") in self.hours:
            v = self.values
            self.counts[
                "Nyman",
                "A2058-validation-" + v["E"],
                "validation-" + v["E"],
                v["D"],
                int(v["B"]),
            ] = (
                float(v["C"]) if v.get("C") not in (None, "", "NA", "NaN") else None
            )


def audit(stage, released):
    raw = stage / "source_sealed"
    hours = {24, 48}
    source = stage / "early_nuclear_counts.csv"
    if released:
        source = stage / "late_nuclear_counts.csv"
        release = json.loads((stage / "f21_physical_release.json").read_text())
        if digest(source) != release["late"]:
            raise ValueError("Physical joint release no longer verifies")
        hours.add(72)
    counts = redacted_original(raw / "Nyman_data_count.mat", hours)
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(raw / "Nyman_pertmel_melteddata.xlsx") as xlsx:
        shared = (
            [
                v.findtext(".//{*}t")
                for v in ET.fromstring(xlsx.read("xl/sharedStrings.xml"))
            ]
            if "xl/sharedStrings.xml" in xlsx.namelist()
            else []
        )
        checker = ValidationClock(hours, shared)
        with xlsx.open("xl/worksheets/sheet1.xml") as xml:
            parse(xml, checker)
        counts.update(checker.counts)
    with (raw / "Harmange_GreenNuc.txt").open() as stream:
        for line in stream:
            if line.startswith("Date Time"):
                break
        names = line.strip().split("\t")
        for line in stream:
            if not line.strip():
                continue
            bits = line.split("\t", 2)
            if float(bits[1]) not in hours:
                continue
            h = int(float(bits[1]))
            fields = next(csv.DictReader([line], fieldnames=names, delimiter="\t"))
            for well in names[2:]:
                counts["Penn", "WM989-20210820", "20210820", well, h] = (
                    float(fields[well]) if fields[well] else None
                )
    checked = Counter()
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    enrolled = set()
    for r in rows:
        key = tuple(r[k] for k in ("site", "plate", "acquisition", "well"))
        if key in enrolled:
            raise ValueError("Duplicate physical sample")
        enrolled.add(key)
        for h in hours:
            wanted = float(r[f"count{h}"]) if r[f"count{h}"] else None
            if counts.get((*key, h)) != wanted:
                raise ValueError(f"{key} at {h} disagrees with primary physical export")
            checked[
                f"{r['cohort']}/{h}/" + ("exact" if wanted is not None else "missing")
            ] += 1
    print(
        json.dumps(
            {
                "physical_rows": len(enrolled),
                "checked": dict(sorted(checked.items())),
                "source_projection_sha256": digest(source),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--released", action="store_true")
    args = p.parse_args()
    audit(args.stage, args.released)
