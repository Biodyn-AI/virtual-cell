"""Read date-stamped, per-well DMSO nuclear counts from Berlin's original instrument sheets."""

import argparse
import collections
import datetime
import hashlib
import json
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from openpyxl.utils.cell import column_index_from_string
from openpyxl.utils.datetime import from_excel

COLUMN = re.compile(r"([A-Z]+)\d+$")
WELL = re.compile(r"\(([A-P]0?[1-9]|[A-P]1[0-9]|[A-P]2[0-4])\)\s*$", re.I)


def cell_value(node, strings):
    if node is None:
        return None
    content = node.findtext("{*}v")
    kind = node.get("t")
    if kind == "s":
        return strings[int(content)]
    if kind == "inlineStr":
        return "".join(t.text or "" for t in node.findall(".//{*}t"))
    return content


def examine_book(path, late=False):
    output, excluded = [], []
    with zipfile.ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = [
                "".join(t.text or "" for t in n.findall(".//{*}t"))
                for n in ET.fromstring(archive.read("xl/sharedStrings.xml"))
            ]
        wb = ET.fromstring(archive.read("xl/workbook.xml"))
        rel = {
            r.attrib["Id"]: r.attrib["Target"]
            for r in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        }
        for tab in wb.findall(".//{*}sheet"):
            sheet = tab.get("name")
            if not re.fullmatch(r"CellNr_\d+", sheet):
                continue
            target = rel[next(v for k, v in tab.attrib.items() if k.endswith("}id"))]
            source = (
                target.lstrip("/")
                if target.startswith("/")
                else posixpath.normpath("xl/" + target)
            )
            data = ET.fromstring(archive.read(source)).find("{*}sheetData")
            sheet_rows = [
                {
                    column_index_from_string(
                        COLUMN.fullmatch(cell.get("r")).group(1)
                    ): cell
                    for cell in row
                }
                for row in data
            ]
            head = {}
            header_index = None
            for index, row in enumerate(sheet_rows):
                # Before the native header occurs, read only textual cells.
                text = {
                    c: cell_value(cell, strings)
                    for c, cell in row.items()
                    if cell.get("t") in ("s", "inlineStr", "str")
                }
                for s in text.values():
                    if s and s.startswith(("Vessel Name:", "Metric:", "Cell Type:")):
                        k, v = s.split(":", 1)
                        head.setdefault(k, v.strip())
                if "Elapsed" in text.values() and "Date Time" in text.values():
                    header_index = index
                    break
            context = {
                "file": path.name,
                "sheet": sheet,
                "vessel": head.get("Vessel Name", ""),
            }
            if (
                header_index is None
                or "nucleus count (per image)" not in head.get("Metric", "").lower()
                or not context["vessel"]
            ):
                excluded.append(
                    {
                        **context,
                        "reason": "missing original nucleus-count export header",
                    }
                )
                continue
            clocks = [c for c, s in text.items() if s == "Elapsed"]
            candidates = []
            for col, s in text.items():
                if (
                    s
                    and "DMSO" in s.upper()
                    and "STD DEV" not in s.upper()
                    and (match := WELL.search(s))
                ):
                    candidates.append((col, match[1].upper(), s))
            duplicates = collections.Counter(w for _, w, _ in candidates)
            if not candidates:
                excluded.append(
                    {**context, "reason": "no original DMSO well in raw header"}
                )
            for col, well, label in candidates:
                identity = {**context, "well": well, "drug_label": label}
                if duplicates[well] != 1:
                    excluded.append(
                        {
                            **identity,
                            "reason": "duplicate physical well in native header",
                        }
                    )
                    continue
                prev = [c for c in clocks if c < col]
                if not prev:
                    excluded.append(
                        {**identity, "reason": "no own instrument elapsed-hour column"}
                    )
                    continue
                c = max(prev)
                actual = {}
                for row in sheet_rows[header_index + 1 :]:
                    v = cell_value(row.get(c), strings)
                    if v is None:
                        continue
                    try:
                        t = float(v)
                    except (ValueError, TypeError):
                        continue
                    if t in (0, 12, 24, 36):
                        actual.setdefault(int(t), []).append(row)
                if any(len(actual.get(t, [])) != 1 for t in (0, 12, 24, 36)):
                    excluded.append(
                        {
                            **identity,
                            "reason": "absent or ambiguous exact instrument clock",
                        }
                    )
                    continue
                first = cell_value(actual[0][0].get(c - 1), strings)
                try:
                    date = (
                        from_excel(float(first)).date() if first is not None else None
                    )
                except (ValueError, TypeError):
                    date = datetime.datetime.fromisoformat(first).date()
                if date is None:
                    raise ValueError(f"No physical starting date for {identity}")
                samples = {}
                # The endpoint column is accessed only on the explicit held reader path.
                for t in ([36] if late else [0, 12, 24]):
                    v = cell_value(actual[t][0].get(col), strings)
                    try:
                        value = float(v)
                    except (TypeError, ValueError):
                        value = math.nan
                    samples[str(t)] = (
                        value if math.isfinite(value) and value >= 0 else None
                    )
                output.append(
                    {
                        **identity,
                        "line": path.stem.split("_ToD_", 1)[1].removesuffix("_2"),
                        "cell_type": head.get("Cell Type", ""),
                        "date": date.strftime("%Y%m%d"),
                        "samples": samples,
                    }
                )
    return output, excluded


def collect(folder):
    meta = json.loads((folder / "article.json").read_text())
    hashes = {x["name"]: x["computed_md5"] for x in meta["files"]}
    all_rows = []
    skipped = []
    for file in sorted((folder / "original_blinded").glob("*.xlsx")):
        if hashlib.md5(file.read_bytes()).hexdigest() != hashes[file.name]:
            raise ValueError("Original workbook changed: " + file.name)
        rows, exclude = examine_book(file)
        all_rows.extend(rows)
        skipped.extend(exclude)
    identity = lambda r: (r["date"], r["vessel"], r["well"])
    copies = collections.Counter(map(identity, all_rows))
    accepted = []
    for r in all_rows:
        if copies[identity(r)] != 1:
            skipped.append(
                {**r, "reason": "duplicate date/vessel/well across original exports"}
            )
        elif any(v is None for v in r["samples"].values()):
            skipped.append(
                {**r, "reason": "missing native observation in measured prefix"}
            )
        else:
            accepted.append(r)
    (folder / "early_projection.json").write_text(
        json.dumps({"rows": accepted, "exclusions": skipped}, indent=2, allow_nan=False)
        + "\n"
    )
    print(
        "original wells per start date",
        collections.Counter(r["date"] for r in accepted),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    collect(cli.parse_args().folder)
