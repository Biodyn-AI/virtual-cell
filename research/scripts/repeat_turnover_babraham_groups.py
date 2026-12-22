"""Project specified physical isotope channels for eligible protein-group genes."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lxml import etree
from openpyxl.utils import get_column_letter
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def early_groups(book, header, samples, valid_genes):
    columns = {}
    for series, sample in sorted(samples.items()):
        run = int(re.fullmatch(r"Human-(\d+)_DIA.raw", sample)[1])
        for ms in (1, 2):
            for channel in (1, 2):
                field = f"[{run}] Human-{run:02d}_DIA.htrms.PG.MS{ms}Channel{channel}"
                columns[series, ms, channel] = get_column_letter(
                    header.index(field) + 1
                )
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    groups = defaultdict(list)
    totals = {"input_rows": 0, "unambiguous_input_rows": 0}
    with ZipFile(book) as archive:
        # Only text in the identifier columns is interpreted as text. Quantitative
        # cells from other times never reach the number decoder.
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            with archive.open("xl/sharedStrings.xml") as source:
                for _, item in etree.iterparse(source, events=("end",), tag=ns + "si"):
                    shared.append("".join(item.itertext()))
                    item.clear()

        def field(cells, column):
            cell = cells.get(column)
            if cell is None:
                return None
            value = cell.findtext(ns + "v")
            if cell.get("t") == "s":
                value = shared[int(value)] if value is not None else None
            if cell.get("t") == "inlineStr":
                value = "".join(cell.itertext())
            return value

        with archive.open("xl/worksheets/sheet1.xml") as source:
            for _, row in etree.iterparse(source, events=("end",), tag=ns + "row"):
                if int(row.get("r")) == 1:
                    continue
                totals["input_rows"] += 1
                cells = {
                    cell.get("r").rstrip("0123456789"): cell
                    for cell in row.iterchildren(ns + "c")
                }

                gene = (field(cells, "B") or "").upper()
                accession = field(cells, "A")
                if gene not in valid_genes or not accession:
                    row.clear()
                    continue
                totals["unambiguous_input_rows"] += 1
                signals = np.full((2, 3, 2), np.nan)
                for j, series in enumerate(sorted(samples)):
                    for ms in (1, 2):
                        pair = [field(cells, columns[series, ms, c]) for c in (1, 2)]
                        if all(v is not None for v in pair):
                            pair = np.asarray(pair, float)
                            if np.isfinite(pair).all() and (pair > 0).all():
                                signals[ms - 1, j] = pair
                if np.isfinite(signals).any():
                    groups[gene].append((accession, signals))
                row.clear()

    payload = {"gene": [], "source_groups": []}
    measurements = ("old", "light", "heavy", "groups")
    for ms in (1, 2):
        for name in measurements:
            payload[f"ms{ms}_{name}"] = []
    for gene, rows in sorted(groups.items()):
        ids = [record[0] for record in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate original protein-group identity")
        signal = np.stack([record[1] for record in rows])
        if not np.isfinite(signal[:, 1]).any():
            continue
        payload["gene"].append(gene)
        payload["source_groups"].append(";".join(sorted(ids)))
        for ms in (1, 2):
            matrix = signal[:, ms - 1]
            values = {name: [] for name in measurements}
            for series in matrix.transpose(1, 0, 2):
                measured = series[np.isfinite(series).all(1)]
                for name, v in zip(
                    measurements[:3],
                    (measured[:, 0] / measured.sum(1), measured[:, 0], measured[:, 1]),
                ):
                    values[name].append(float(np.median(v)) if len(v) else np.nan)
                values["groups"].append(len(measured))
            for name in measurements:
                payload[f"ms{ms}_{name}"].append(values[name])
    arrays = {name: np.asarray(values) for name, values in payload.items()}
    arrays["physical"] = np.array(sorted(samples))
    totals["enrolled_genes"] = len(arrays["gene"])
    totals["per_series_ms2"] = (
        np.isfinite(arrays["ms2_old"]).sum(0).tolist()
        if len(arrays["gene"])
        else [0] * len(samples)
    )
    return arrays, totals


def main(root):
    plan = json.loads((root / "registration.json").read_text())
    source = root / "source"
    book = source / "Human.xlsx"
    if digest(book) != plan["sha256"]["Human.xlsx"]:
        raise ValueError("Human workbook changed")
    fasta = source / "UP000005640_reviewed.fasta"
    manifest = json.loads((source / "UP000005640_reviewed.json").read_text())
    if digest(fasta) != manifest["uncompressed_sha256"]:
        raise ValueError("Human reference changed")
    with fasta.open() as stream:
        genes = {
            m[1].upper()
            for line in stream
            if line.startswith(">") and (m := re.search(r"\bGN=(\S+)", line))
        }
    arrays, summary = early_groups(
        book, plan["header"], plan["physical_runs"]["6"], genes
    )
    path = root / "author_group_early.npz"
    save_npz(path, arrays)
    save_json(
        path.with_suffix(".json"),
        summary
        | {
            "input_sha256": digest(book),
            "source_registration_sha256": digest(root / "registration.json"),
            "fasta_sha256": digest(fasta),
            "output_sha256": digest(path),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    main(cli.parse_args().root)
