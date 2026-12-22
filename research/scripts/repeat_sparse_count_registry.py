"""Reconcile the early physical records with original plate maps and pin all sources."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import openpyxl
from repeat_sparse_count_sources import digest, group_key


def well_id(well):
    return well[0] + str(int(well[1:]))


def original_maps(metadata):
    assignment = {}
    for path in sorted((metadata / "Heiser_pipeline/metadata").glob("*.xlsx")):
        workbook = openpyxl.load_workbook(path, read_only=True)
        for sheet in workbook:
            rows = iter(sheet.values)
            headings = next(rows)
            for row in rows:
                values = dict(zip(headings, row, strict=True))
                if values["Well"] and values["Drug1"]:
                    key = (path.stem, well_id(values["Well"]))
                    if key in assignment:
                        raise ValueError(f"Duplicated plate-map key {key}")
                    assignment[key] = values
        workbook.close()
    return assignment


def verify_assignment(rows, metadata):
    maps = original_maps(metadata)
    with (metadata / "idr0119-screenA-annotation.csv").open() as source:
        idr = {(v["Plate"], well_id(v["Well"])): v for v in csv.DictReader(source)}
    panels = {}
    counts = {"mapped_treated": 0, "mapped_controls": 0, "idr_treated": 0}
    for v in rows:
        if v["site"] != "Oregon":
            continue
        plate, well, drug, dose = (
            v["plate"],
            well_id(v["well"]),
            v["drug"],
            float(v["dose"]),
        )
        key = (plate, well)
        panels.setdefault(plate, set()).add((well, drug, dose))
        if key in maps:
            info = maps[key]
            if (
                info["Drug1"] != drug
                or info["Drug1ConcentrationUnits"] != "nM"
                or abs(float(info["Drug1Concentration"]) / 1000 - dose) > 1e-10
            ):
                raise ValueError(f"Original experimental assignment disagrees on {key}")
            counts["mapped_treated" if dose else "mapped_controls"] += 1
        elif plate != "MD00801":
            raise ValueError(f"Original experimental assignment missing on {key}")
        entry = idr[key]
        if dose:
            if (
                entry["Compound 1 Name"] != drug
                or abs(
                    float(entry["Compound 1 Concentration (microMolar)"]) / 1000 - dose
                )
                > 1e-10
            ):
                raise ValueError(f"IDR drug/numerical dose disagrees on {key}")
            counts["idr_treated"] += 1
        elif entry["Control Type"] != "Negative Control":
            raise ValueError(f"IDR control status disagrees on {key}")
    if panels["MD00801"] != panels["MD00401"]:
        raise ValueError("MD00801 no longer matches the original MD00401 plate layout")
    if {(drug, dose) for _, drug, dose in panels["MD00801"]} != {
        (drug, dose) for _, drug, dose in panels["MD00601"]
    }:
        raise ValueError("MD00601 does not repeat the same drug concentrations")
    return counts


def verify_original(path, tree, name):
    """Match the original Git blob ID including its byte-length header."""
    sha = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    if sha.hexdigest() != tree[name]:
        raise ValueError(f"Source differs from published Git object: {name}")


def register(stage):
    metadata = stage / "source_metadata"
    with (stage / "early_nuclear_counts.csv").open() as stream:
        early = list(csv.DictReader(stream))
    audited = verify_assignment(early, metadata)
    pinned = [stage / "frozen_acquisition_plan.md", metadata / "Heiser.xml"]
    krakow = json.loads((metadata / "krakow_dataverse_metadata.json").read_text())
    indexed = {f["dataFile"]["id"]: f["dataFile"] for f in krakow["files"]}
    for local, source_id in [
        (stage / "source_sealed/nucleus_counts_JuliStage_PANC-1.xlsx", 34102),
        (metadata / "krakow_readme.txt", 34128),
    ]:
        if (
            hashlib.md5(local.read_bytes()).hexdigest()
            != indexed[source_id]["checksum"]["value"]
        ):
            raise ValueError(f"Kraków repository checksum disagrees for {local.name}")
        pinned.append(local)
    pinned.append(metadata / "krakow_dataverse_metadata.json")
    files = sorted((stage / "source_sealed/Heiser/data").glob("*/*.csv"))
    for name, additions in [
        (
            "Heiser_code_tree.json",
            [(p, "data/" + p.parent.name + "/" + p.name) for p in files]
            + [
                (p, str(p.relative_to(metadata / "Heiser")))
                for p in (metadata / "Heiser").rglob("*")
                if p.is_file()
            ],
        ),
        (
            "Heiser_pipeline_tree.json",
            [
                (p, str(p.relative_to(metadata / "Heiser_pipeline")))
                for p in (metadata / "Heiser_pipeline").rglob("*")
                if p.is_file()
            ],
        ),
        (
            "Heiser_IDR_tree.json",
            [
                (p, p.name if p.name == "idr0119-study.txt" else "screenA/" + p.name)
                for p in metadata.glob("idr0119-*")
            ],
        ),
    ]:
        tree_path = metadata / name
        tree = {v["path"]: v["sha"] for v in json.loads(tree_path.read_text())["tree"]}
        for p, original in additions:
            verify_original(p, tree, original)
            pinned.append(p)
        pinned.append(tree_path)
    sites = {}
    for site in ("Kraków", "Oregon"):
        rows = [v for v in early if v["site"] == site]
        positive = [v for v in rows if float(v["dose"]) > 0]
        sites[site] = {
            "physical_histories": len(rows),
            "physical_treated": len(positive),
            "treated_groups": len({group_key(v) for v in positive}),
            "plates_or_backgrounds": sorted({v["plate"] for v in rows}),
            "cell_lines": sorted({v["line"] for v in rows}),
            "positive_drugs": sorted({v["drug"] for v in positive}),
        }
    registry = {
        "family": 20,
        "target": "72-hour absolute nuclear count at fixed physical fields",
        "inputs_hours": [24, 48],
        "group_key": ["site", "plate", "line", "drug", "dose in µM"],
        "physical_key": ["group_key", "acquisition", "well"],
        "early_file": "early_nuclear_counts.csv",
        "early_sha256": digest(stage / "early_nuclear_counts.csv"),
        "sites": sites,
        "assignment_check": audited,
        "Oregon_source_unit": "nM, including the MD00801 replicate layout; IDR archive header conflicts with original plate workbooks.",
        "source_ids": {
            "Kraków": "doi:10.57903/UJ/S18L27, file 34102",
            "Oregon": "doi:10.1038/s41467-023-39122-z, IDR0119; Git object IDs in pinned tree manifests",
        },
        "pinned_files": {str(p.relative_to(stage)): digest(p) for p in sorted(pinned)},
    }
    dest = stage / "frozen_source_registry.json"
    serial = json.dumps(registry, indent=2, ensure_ascii=False) + "\n"
    if dest.exists() and dest.read_text() != serial:
        raise ValueError("Source registry already exists and differs")
    dest.write_text(serial)
    print("Registry", digest(dest), "early", registry["early_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    register(parser.parse_args().stage)
