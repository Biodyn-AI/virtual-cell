"""Project only design fields from Helsinki wells and cross-reference Sanger compound names."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

META = ("PairIndex", "Drug1", "Drug2", "Conc1", "Conc2", "ConcUnit", "Cell")
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def design_rows(path):
    # The 192-matrix workbook incorrectly reports a one-cell sheet dimension.
    # Select fields in XML before inspecting contents, bypassing that declaration.
    with zipfile.ZipFile(path) as book:
        strings = [
            "".join(node.itertext())
            for node in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        with book.open("xl/worksheets/sheet1.xml") as stream:
            fields = {}
            for _, row in ET.iterparse(stream, events=("end",)):
                if row.tag != NS + "row":
                    continue
                idx = int(row.attrib["r"])
                one = {}
                for c in row:
                    letter = re.match("[A-Z]+", c.attrib["r"]).group()
                    if idx > 1 and letter not in fields:
                        continue
                    v = c.findtext(NS + "v")
                    if v is None:
                        continue
                    if c.get("t") == "s":
                        v = strings[int(v)]
                    if idx == 1 and v in META:
                        fields[letter] = v
                    elif idx > 1:
                        one[fields[letter]] = v
                if idx == 1:
                    if set(fields.values()) != set(META):
                        raise ValueError(f"{path.name} unexpected header {fields}")
                elif set(one) == set(META):
                    yield {**one, "row": idx}
                row.clear()


def token(name):
    return re.sub("[^a-z0-9]", "", str(name).casefold())


def audit(root, destination):
    destination.mkdir(exist_ok=True, parents=True)
    records = []
    for f in sorted(destination.glob("*.xlsx")):
        frame = pd.DataFrame.from_records(design_rows(f))
        for (pair, cell, a, b), g in frame.groupby(
            ["PairIndex", "Cell", "Drug1", "Drug2"], sort=False
        ):
            coords = {
                (float(x), float(y)): i
                for x, y, i in g[["Conc1", "Conc2", "row"]].itertuples(
                    index=False, name=None
                )
            }
            if len(coords) != len(g):
                raise ValueError("Duplicate concentration within matrix")
            ax = [sorted({c[j] for c in coords if c[j] > 0}) for j in (0, 1)]
            if min(map(len, ax)) < 3:
                continue
            aa, bb = [v[(len(v) - 1) // 2 - 1 : (len(v) - 1) // 2 + 2] for v in ax]
            if len(aa) != 3 or len(bb) != 3:
                raise ValueError("Incomplete axis")
            available = all((i, j) in coords for i in [0, *aa] for j in [0, *bb])
            if not available:
                continue
            mat = [coords[i, j] for i in aa for j in bb]
            rec = {
                "workbook": f.name,
                "matrix": pair,
                "cell": cell,
                "first": a,
                "second": b,
                "units": ",".join(sorted(set(g.ConcUnit))),
                "positive_a": len(ax[0]),
                "positive_b": len(ax[1]),
                "control_row": coords[0, 0],
                "center_row": mat[4],
                "response_cells_opened": 0,
            }
            for i, n in enumerate(k for j, k in enumerate(mat) if j != 4):
                rec[f"neighbor{i}"] = n
            for i, value in enumerate(aa):
                rec[f"mono_a{i}"] = coords[value, 0]
            for i, value in enumerate(bb):
                rec[f"mono_b{i}"] = coords[0, value]
            rec["sha_id"] = hashlib.sha256(
                f"{f.name}/{pair}/{a}/{b}/{cell}".encode()
            ).hexdigest()
            records.append(rec)
    table = pd.DataFrame.from_records(records)
    table.to_csv(destination / "matrix_metadata_roster.csv.gz", index=False)
    sanger = set()
    annotation = {}
    for file in sorted((destination / "sanger_annotation").glob("*.csv")):
        fields = ["lib1_ID", "lib1_name", "lib2_ID", "lib2_name"]
        entries = pd.read_csv(file, usecols=fields)[fields].drop_duplicates()
        for first, name_a, second, name_b in entries.itertuples(index=False, name=None):
            for ident, name in ((first, name_a), (second, name_b)):
                if annotation.setdefault(ident, name) != name:
                    raise ValueError(
                        f"Sanger drug identifier {ident} has multiple names"
                    )
    with zipfile.ZipFile(root) as z:
        for name in z.namelist():
            if not name.endswith(".csv"):
                continue
            with z.open(name) as stream:
                cols = ["lib1_drug_id", "lib2_drug_id"]
                for chunk in pd.read_csv(stream, usecols=cols, chunksize=100000):
                    ordered = (
                        chunk[cols]
                        .dropna()
                        .drop_duplicates()
                        .itertuples(index=False, name=None)
                    )
                    sanger.update(
                        tuple(sorted((token(annotation[a]), token(annotation[b]))))
                        for a, b in ordered
                    )
    h = {
        tuple(sorted((token(a), token(b))))
        for a, b in table[["first", "second"]].itertuples(index=False, name=None)
    }
    hnames, snames = ({v for pair in cohort for v in pair} for cohort in (h, sanger))
    crosswalk = {}
    verified_pairs = {}
    audit_path = destination / "pubchem_ids.json"
    if audit_path.is_file():
        for name, record in json.loads(audit_path.read_text()).items():
            items = record.get("properties", [])
            keys = {
                item["InChIKey"].split("-")[0] for item in items if "InChIKey" in item
            }
            if len(keys) == 1:
                crosswalk[token(name)] = keys.pop()
        for tag, group in (("Helsinki", h), ("Sanger", sanger)):
            verified_pairs[tag] = {
                tuple(sorted((crosswalk[a], crosswalk[b])))
                for a, b in group
                if a in crosswalk and b in crosswalk
            }
    overlap = verified_pairs.get("Helsinki", set()) & verified_pairs.get(
        "Sanger", set()
    )
    return {
        "helsinki_matrices": len(table),
        "compounds": len(hnames),
        "drug_pairs": len(h),
        "cell_models": len(set(table.cell)),
        "cell_labels": table.cell.value_counts().to_dict(),
        "size_by_positive_axes": {
            str(k): int(v)
            for k, v in table.groupby(["positive_a", "positive_b"]).size().items()
        },
        "physical_plate_ids_present": False,
        "replicate_ids_present": False,
        "sanger_named_pairs": len(sanger),
        "sanger_native_ids": len(annotation),
        "pubchem_verified_connectivities": len(set(crosswalk.values())),
        "verified_pair_counts": {k: len(v) for k, v in verified_pairs.items()},
        "common_verified_pairs": sorted(overlap),
        "shared_connectivity_names": sorted(
            k
            for k in hnames
            if k in crosswalk
            and crosswalk[k] in {crosswalk[s] for s in snames if s in crosswalk}
        ),
        "shared_spelling_compounds": sorted(hnames & snames),
        "shared_spelling_pairs": sorted(h & sanger),
        "response_values_used": 0,
        "acquisition": "Helsinki FIMM 72h CellTiter-Glo relative viability from DMSO and benzethonium chloride reference wells. Data deposited as one row per dose in each PairIndex/cell workbook matrix.",
        "source_revision": (destination / "source_revision.txt").read_text().strip(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sanger", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    (args.destination / "coverage.json").write_text(
        json.dumps(audit(args.sanger, args.destination), indent=2) + "\n"
    )
