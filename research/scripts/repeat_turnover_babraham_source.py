"""Register the Babraham human run identities from author code and workbook headers."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import openpyxl


def human_runs(program):
    # The mouse study uses different intervals for the same run numbers.
    human = program.split("col_data <- human_t$columnNo", 1)[1]
    matches = re.findall(
        r'if\s*\(col_data\[i\]\s*==\s*(\d+)\)\s*\{\s*time\s*<-\s*(\d+)\s*replicate\s*<-\s*"([ABC])"',
        human,
    )
    runs = {str(t): {} for t in (0, 6, 24, 48, 96)}
    if len(matches) != 15 or {int(n) for n, _, _ in matches} != set(range(1, 16)):
        raise ValueError("Incomplete human run definition")
    for number, hours, replicate in matches:
        if hours not in runs or replicate in runs[hours]:
            raise ValueError("Duplicated or unregistered human time and replicate")
        runs[hours][replicate] = f"Human-{int(number):02d}_DIA.raw"
    if any(set(group) != set("ABC") for group in runs.values()):
        raise ValueError("Missing human biological replicate")
    return runs


def registration(source):
    def read(name):
        return json.loads((source / name).read_text())

    code = source / "halflife.estimate.R"
    code_bytes = code.read_bytes()
    inventory = read("code_inventory.json")
    blob = next(
        row["sha"]
        for row in inventory["tree"]
        if row["path"] == "SILAC/halflife.estimate.R"
    )
    if (
        hashlib.sha1(f"blob {len(code_bytes)}\0".encode() + code_bytes).hexdigest()
        != blob
    ):
        raise ValueError("Author mapping differs from the original Git blob")
    runs = human_runs(code_bytes.decode())
    native = {r["fileName"]: r for r in read("manifest.json")}
    wb = openpyxl.load_workbook(source / "Human.xlsx", read_only=True, data_only=True)
    try:
        sheet = wb.worksheets[0]
        if len(wb.worksheets) != 1:
            raise ValueError("Unexpected author workbook layout")
        header = list(next(sheet.iter_rows(min_row=1, max_row=1, values_only=True)))
        expected = [
            "PG.ProteinGroups",
            "PG.Genes",
            "PG.ProteinDescriptions",
            "PG.ProteinNames",
        ]
        expected += [
            f"[{i}] Human-{i:02d}_DIA.htrms.PG.MS{level}Channel{channel}"
            for level in [1, 2]
            for channel in [1, 2]
            for i in range(1, 16)
        ]
        if header != expected:
            raise ValueError("Chronological source columns changed")
        row_count = sheet.max_row - 1
    finally:
        wb.close()
    files = {}
    for groups in runs.values():
        for name in groups.values():
            item = native[name]
            files[name] = {
                "bytes": item["fileSizeBytes"],
                "accession": item["accession"],
                "ftp": next(
                    loc["value"]
                    for loc in item["publicFileLocations"]
                    if loc["name"] == "FTP Protocol"
                ),
            }
    evidence = [
        "Human.xlsx",
        "halflife.estimate.R",
        "manifest.json",
        "metadata.json",
        "registry.xml",
        "PXD053697_community_annotated.sdrf.tsv",
    ]
    return {
        "accession": "PXD053697",
        "author_commit": inventory["pinned_commit"],
        "physical_runs": runs,
        "raw": files,
        "source_rows_including_unassessed_protein_groups": row_count,
        "header": header,
        "sha256": {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in evidence
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    record = registration(args.source)
    encoded = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.output.exists() and args.output.read_text() != encoded:
        raise ValueError("Existing registration differs")
    args.output.write_text(encoded)
