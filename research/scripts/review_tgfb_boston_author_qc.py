"""Repeat the native Boston evaluation on the 1,913-cell author-curated supplementary matrix."""
import argparse
import csv
import gzip
import re
from pathlib import Path
from xml.etree import ElementTree
import zipfile

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_six_day_single_cell import ARRAY, DAYS, FORECAST, evaluate_counts


def geo_barcode(label):
    # The workbook numbers all bulk time points including day 2; single-cell GEO skips that sample.
    cell, tag = label.split("_")
    day = {"T0": 0, "T5": 4, "T6": 5, "T7": 6}.get(tag)
    return None if day is None else (f"{cell}_T{day}", day)


def worksheet_rows(workbook):
    # Stream one complete physical row at a time. The dense worksheet expands to 610 MB.
    carry = b""
    with workbook.open("xl/worksheets/sheet12.xml") as stream:
        while chunk := stream.read(1 << 20):
            rows = (carry + chunk).split(b"</row>")
            carry = rows.pop()
            for row in rows:
                yield re.findall(rb"<v>([^<]+)</v>", row)


def review(workbook, raw):
    require(sha(workbook) == "b7f656e4e452cf7518ea6f08aa4b927453f56b2828307747f5e514a1f8f8ae49" and
            sha(raw) == "de6e971ffd4f4d5a99521e6ada61295b3ed38115a57b8d4f79109bf18c6a2365", "Changed assays")
    main = RESULTS / "tgfb_six_day_single_cell_transfer.json.gz"
    original = read_json(main)
    require(sha(FORECAST) == original["native_forecast_sha256"] and sha(ARRAY) == original["array_sha256"],
            "Changed original prediction or Boston array")
    by_symbol = {s:g for g,s in original["physical_symbols"].items()}
    historical = read_json(RESULTS / "tgfb_sustained_rna_forecasts.json.gz")["historical"]
    counts, detected, indices, calibration = [], {}, {}, {}
    with zipfile.ZipFile(workbook) as packed:
        strings = ["".join(r.itertext()) for r in ElementTree.fromstring(packed.read("xl/sharedStrings.xml"))]
        rows = worksheet_rows(packed)
        labels = [strings[int(x)] for x in next(rows)]
        require(len(labels) == len(set(labels)) == 1914 and labels[0] == "Gene.names", "Changed author cell design")
        mapped = [(i, geo_barcode(label)) for i,label in enumerate(labels[1:], 1)]
        names = [v[0] for _,v in mapped if v is not None]
        require(len(set(names)) == len(names), "Duplicate QC cell")
        physical = [i for i,v in mapped if v is not None]
        groups = [[i for i,v in mapped if v is not None and v[1] == d] for d in DAYS]
        for values in rows:
            require(len(values) == len(labels), "A QC workbook row has missing cells")
            symbol = strings[int(values[0])]
            group_counts = [np.asarray([values[i] for i in group], dtype=int) for group in groups]
            counts.append([v.sum() for v in group_counts])
            if symbol in by_symbol:
                g = by_symbol[symbol]
                require(g not in indices, "Duplicate filtered target")
                indices[g] = len(counts)-1
                detected[g] = [int((v>0).sum()) for v in group_counts]
            elif len(calibration) < 48:
                calibration[symbol] = np.asarray([values[i] for i in physical],dtype=int)
    # Validate the two different clock labels on exact same-cell count fingerprints, excluding all targets.
    found = set()
    with gzip.open(raw, "rt") as stream:
        reader = csv.reader(stream,delimiter="\t")
        header = next(reader)
        match = [header.index(n) for n in names]
        for row in reader:
            if row[0] in calibration:
                require(np.array_equal([int(row[i]) for i in match],calibration[row[0]]), "Clock/barcode mismatch")
                found.add(row[0])
    require(found == set(calibration) and len(found)==48, "Incomplete independent clock mapping")
    matrix=np.asarray(counts)
    require(len(matrix)==9785, "Unexpected filtered feature count")
    outcomes, factors = evaluate_counts(matrix,indices,read_json(FORECAST),read_json(ARRAY)["cohorts"]["Boston"],historical)
    return dict(outcomes=outcomes, samples={d:dict(geo_tag=f"T{d}",filtered_cells=len(groups[i]),
                total_UMI=int(matrix[:,i].sum())) for i,d in enumerate(DAYS)}, source_sha256=sha(workbook),
                GEO_sha256=sha(raw), original_score_sha256=sha(main), retained_genes=len(matrix), barcode_checks=len(found)*len(names),
                median_ratio_factors=factors.tolist(), missing=sorted(set(by_symbol.values())-set(indices)),
                detected_cells=detected, target_UMI={g:matrix[i].tolist() for g,i in indices.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workbook",type=Path)
    cli.add_argument("raw",type=Path)
    args=cli.parse_args()
    save(RESULTS / "tgfb_six_day_boston_author_qc.json.gz", review(args.workbook,args.raw))
