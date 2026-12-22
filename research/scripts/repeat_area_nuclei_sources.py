"""Qualify new endpoints from physical clocks, without reading either post-36 h optical channel."""

import argparse
import collections
import concurrent.futures
import csv
import json
import posixpath
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


def original_directory(url, hours, portion, read_ifd):
    header, size = portion(url, 0, 8)
    if header[:4] != b"II*\0":
        raise ValueError("Unexpected original TIFF header")
    first = struct.unpack_from("<I", header, 4)[0]
    _, second = read_ifd(url, first)
    step = second - first
    if step <= 0:
        raise ValueError("Movie has no fixed frame step")
    clocks = {}
    last_frame, last_pos = 0, first
    for hour in sorted(hours):
        frame = 6 * hour
        pos = first + frame * step
        row = {"covered": False}
        if pos + 2 < size:
            try:
                tags, successor = read_ifd(url, pos)
                if successor not in (0, pos + step):
                    raise ValueError("Nonuniform TIFF directory layout")
            except ValueError:
                # The final TIFF directory can have a different size, followed by OME XML.
                # Follow actual directory links from the last verified physical frame.
                pos = last_pos
                for _ in range(last_frame, frame):
                    _, pos = read_ifd(url, pos)
                    if not pos:
                        break
                if pos:
                    tags, _ = read_ifd(url, pos)
            if pos:
                row.update(
                    covered=True,
                    ifd=pos,
                    width=tags[256][2],
                    height=tags[257][2],
                    bits=tags[258][2],
                    compression=tags[259][2],
                    channels=tags[277][2],
                )
                last_frame, last_pos = frame, pos
        clocks[str(hour)] = row
    return {"size": size, "first_ifd": first, "step": step, "clocks": clocks}


def eligible_site_clock(berlin, munich):
    return next((h for h in (48, 42) if min(berlin[str(h)], munich[str(h)]) >= 3), None)


def berlin_clock(book, rows):
    from repeat_three_clock_berlin import cell_value

    with zipfile.ZipFile(book) as z:
        strings = (
            [
                "".join(n.itertext())
                for n in ET.fromstring(z.read("xl/sharedStrings.xml"))
            ]
            if "xl/sharedStrings.xml" in z.namelist()
            else []
        )
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rel = {
            r.get("Id"): r.get("Target")
            for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        sheets = {
            s.get("name"): rel[
                next(v for k, v in s.attrib.items() if k.endswith("}id"))
            ]
            for s in wb.findall(".//{*}sheet")
        }
        out = {}
        for sheet in sorted({r["sheet"] for r in rows}):
            xml = sheets[sheet]
            xml = (
                xml.lstrip("/")
                if xml.startswith("/")
                else posixpath.normpath("xl/" + xml)
            )
            records = ET.fromstring(z.read(xml)).findall(".//{*}sheetData/{*}row")
            for r in (r for r in rows if r["sheet"] == sheet):
                clocks = []
                for i, record in enumerate(records):
                    header = [
                        (cell, cell_value(cell, strings))
                        for cell in record
                        if cell.get("t") in ("s", "str", "inlineStr")
                    ]
                    values = [value for _, value in header]
                    if r["drug_label"] not in values or "Elapsed" not in values:
                        continue
                    idx = values.index(r["drug_label"])
                    clock = next(
                        (c for c, v in reversed(header[:idx]) if v == "Elapsed"), None
                    )
                    if clock is None:
                        continue
                    letter = re.sub(r"\d+$", "", clock.get("r"))
                    for following in records[i + 1 :]:
                        native = next(
                            (
                                c
                                for c in following
                                if re.sub(r"\d+$", "", c.get("r")) == letter
                            ),
                            None,
                        )
                        try:
                            clocks.append(float(cell_value(native, strings)))
                        except (TypeError, ValueError):
                            continue
                out[(r["date"], r["vessel"], r["well"])] = {
                    str(h): clocks.count(h) == 1 for h in (42, 48)
                }
        return out


def berlin(previous, model, target):
    samples = json.loads((previous / "Berlin/early_projection.json").read_text())[
        "rows"
    ]
    with (model / "repro/berlin_phase_confluence.csv").open() as stream:
        matched = {tuple(json.loads(r["group_id"])[1:]) for r in csv.DictReader(stream)}
    files = collections.defaultdict(list)
    for r in samples:
        key = r["date"], r["vessel"], r["well"]
        if key in matched:
            files[r["file"]].append(r)
    out = {}
    for name, rows in files.items():
        out.update(berlin_clock(previous / "Berlin/original_blinded" / name, rows))
    if set(out) != matched:
        raise ValueError(
            "Original clock source differs from matched preceding observations"
        )
    (target / "Berlin/clock_coverage.json").write_text(
        json.dumps(
            [
                {"date": d, "vessel": v, "well": w, "clocks": clocks}
                for (d, v, w), clocks in sorted(out.items())
            ],
            indent=2,
        )
        + "\n"
    )


def munich_worker():
    from repeat_three_clock_munich import portion, read_ifd

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:

        def resolve(entry):
            return {
                **entry,
                "source": original_directory(
                    entry["url"], [0, 12, 24, 36, 42, 48], portion, read_ifd
                ),
            }

        for record in pool.map(resolve, json.load(sys.stdin)):
            print(json.dumps(record, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("berlin", "munich_worker"))
    cli.add_argument("previous", type=Path, nargs="?")
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("target", type=Path, nargs="?")
    args = cli.parse_args()
    if args.action == "berlin":
        berlin(args.previous, args.model, args.target)
    else:
        munich_worker()
