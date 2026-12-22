"""Role-gated native blood-gas projection for a conditional equilibrium assay."""

import argparse
import csv
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pressure_37(pressure, temperature):
    # Davis uses Fig. 3 of Severinghaus 1979. The 0.243 is outside the exponent.
    coefficient = 0.013 + 0.058 / (1 + 0.243 * (pressure / 100) ** 3.88)
    return pressure * math.exp(coefficient * (37 - temperature))


def valid_gases(oxygen, carbon_dioxide, acidity):
    return 0 < oxygen <= 800 and 0 < carbon_dioxide <= 250 and 6 < acidity <= 8.5


def assign_roles(rows):
    groups = defaultdict(list)
    roles = {}
    seen = set()
    for row in rows:
        key = (row["site"], row["person"], row["ordinal"])
        if key in seen or row["id"] in roles:
            raise ValueError(f"Duplicate physical sample {key}")
        seen.add(key)
        roles[row["id"]] = "unpaired"
        groups[key[:2]].append(row)
    for (site, _), group in groups.items():
        first = min(group, key=lambda row: row["ordinal"])
        if len(group) < 2 or (site == "Istanbul" and first["ordinal"] != 1):
            continue
        for row in group:
            roles[row["id"]] = first["id"]
        roles[first["id"]] = "reference"
    return roles


def native_cells(path, allowed):
    """Decode only coordinates authorized by the current role, including shared strings."""
    selected = {}
    with zipfile.ZipFile(path) as book:
        with book.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in ET.iterparse(sheet, events=["end"]):
                if not row.tag.endswith("}row"):
                    continue
                for cell in row.findall("{*}c"):
                    address = cell.get("r")
                    if not allowed(address):
                        continue
                    value = cell.findtext("{*}v")
                    if value is not None:
                        selected[address] = (cell.get("t"), value)
                    elif cell.get("t") == "inlineStr":
                        selected[address] = (None, "".join(cell.itertext()))
                row.clear()
        needed = {int(value) for kind, value in selected.values() if kind == "s"}
        strings = {}
        if needed:
            with book.open("xl/sharedStrings.xml") as stream:
                index = 0
                for _, item in ET.iterparse(stream, events=["end"]):
                    if item.tag.endswith("}si"):
                        if index in needed:
                            strings[index] = "".join(
                                node.text or ""
                                for node in item.iter()
                                if node.tag.endswith("}t")
                            )
                        item.clear()
                        index += 1
    return {
        addr: strings[int(value)] if kind == "s" else value
        for addr, (kind, value) in selected.items()
    }


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def input_rows(source):
    rows = []
    for site, columns, first in [
        ("Davis", {"A", "E", "I", "R", "AK", "AS", "AT", "AU"}, 2),
        (
            "Istanbul",
            {"A", "AI", "AJ", "AK", "AL", "AM", "AN", "AO", "AP", "AQ"},
            4,
        ),
    ]:

        def allowed(address, columns=columns, first=first):
            match = re.fullmatch(r"([A-Z]+)([0-9]+)", address)
            return match.group(1) in columns and int(match.group(2)) >= first

        cells = native_cells(source / "native" / (site + ".xlsx"), allowed)
        indices = sorted(
            int(addr[1:]) for addr in cells if re.fullmatch(r"A[0-9]+", addr)
        )
        for index in indices:
            person = cells["A" + str(index)]
            if site == "Davis":
                sample = cells["I" + str(index)].split("-")
                if len(sample) != 2 or sample[0] != person:
                    raise ValueError("Inconsistent original participant and specimen")
                delay = number(cells.get("AK" + str(index)))
                if not 0 <= delay <= 80:
                    continue
                clocks = [(int(sample[1]), "AU", "AT", "R", "S")]
                temperature = number(cells.get("AS" + str(index)))
                age = number(cells.get("E" + str(index)))
            else:
                clocks = [
                    (1, "AI", "AL", "AO", "AR"),
                    (2, "AJ", "AM", "AP", "AS"),
                    (3, "AK", "AN", "AQ", "AT"),
                ]
                temperature, age = 37.0, math.nan
            for ordinal, h, c, o, target in clocks:
                acidity, co2, o2 = [
                    number(cells.get(k + str(index))) for k in (h, c, o)
                ]
                if not valid_gases(o2, co2, acidity) or not math.isfinite(temperature):
                    continue
                rows.append(
                    {
                        "id": f"{site}/{person}/{ordinal}",
                        "site": site,
                        "person": person,
                        "ordinal": ordinal,
                        "native_target": target + str(index),
                        "temperature": temperature,
                        "ph": acidity,
                        "pco2": co2,
                        "po2": o2,
                        "po2_37": pressure_37(o2, temperature),
                        "age_months": age,
                    }
                )
    roles = assign_roles(rows)
    for row in rows:
        row["role"] = roles[row["id"]]
    return rows


def write_csv(path, rows):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open("x") as out:
        json.dump(value, out, sort_keys=True, indent=2)
        out.write("\n")


def decode(source, rows):
    values = {}
    for site in ("Davis", "Istanbul"):
        site_rows = [row for row in rows if row["site"] == site]
        addresses = {row["native_target"] for row in site_rows}
        cells = native_cells(
            source / "native" / (site + ".xlsx"), addresses.__contains__
        )
        for row in site_rows:
            v = number(cells.get(row["native_target"]))
            values[row["id"]] = v if math.isfinite(v) and 0 <= v <= 100 else ""
    return [
        {
            "id": row["id"],
            "site": row["site"],
            "person": row["person"],
            "native_target": row["native_target"],
            "measured_so2": values[row["id"]],
        }
        for row in rows
    ]


def project(source, model, stage, auth):
    registry = json.loads((source / "source_registry.json").read_text())
    for name, sha in registry["files"].items():
        if digest(source / name) != sha:
            raise ValueError(f"Source registry mismatch for {name}")
    registry_hash = digest(source / "source_registry.json")
    rows = input_rows(source)
    if stage == "roster":
        write_csv(source / "roster.csv", rows)
        counts = defaultdict(lambda: defaultdict(int))
        for row in rows:
            role = (
                row["role"]
                if row["role"] in ("reference", "unpaired")
                else "conditional_target"
            )
            counts[row["site"]][role] += 1
        write_json(
            source / "roster_receipt.json",
            {
                "source": registry_hash,
                "roster": digest(source / "roster.csv"),
                "counts": counts,
            },
        )
        return
    receipt = json.loads((source / "roster_receipt.json").read_text())
    if receipt["source"] != registry_hash or receipt["roster"] != digest(
        source / "roster.csv"
    ):
        raise ValueError("Source or physical roster changed")
    if stage == "references":
        if auth != digest(source / "roster_receipt.json"):
            raise ValueError(
                "Reference gate requires the exact two-site physical roster"
            )
        chosen = [r for r in rows if r["role"] == "reference"]
        decoded = decode(source, chosen)
        write_csv(source / "references.csv", decoded)
        write_json(
            source / "reference_receipt.json",
            {
                "roster_sha256": auth,
                "references_sha256": digest(source / "references.csv"),
                "count": len(decoded),
            },
        )
        return
    seal_path = model / "joint_seal.json"
    if digest(seal_path) != auth:
        raise ValueError(
            "Held observations require the authenticated joint numerical issuer"
        )
    seal = json.loads(seal_path.read_text())
    if (
        seal["family"] != 62
        or seal["roster_sha256"] != receipt["roster"]
        or seal["source_registry_sha256"] != registry_hash
    ):
        raise ValueError("Wrong family or original source/bank")
    if seal["references_sha256"] != digest(source / "references.csv"):
        raise ValueError("Changed original reference values")
    from numpy import isfinite, load

    for name, sha in seal["files"].items():
        if digest(model / name) != sha:
            raise ValueError("Broken numerical seal " + name)
    for field in ("conditional", "uncalibrated"):
        targets = [
            r["id"]
            for r in rows
            if r["role"] != "reference"
            and (field == "uncalibrated" or r["role"] != "unpaired")
        ]
        path = model / seal["banks"][field]
        if seal["files"].get(seal["banks"][field]) != digest(path):
            raise ValueError("Unpinned field " + field)
        with load(path, allow_pickle=False) as issue:
            if (
                issue["ids"].tolist() != targets
                or seal["nominees"][field] not in issue["names"].tolist()
            ):
                raise ValueError("Incomplete physical roster or nominee for " + field)
            if (
                issue["values"].shape != (len(issue["names"]), len(targets))
                or not isfinite(issue["values"]).all()
            ):
                raise ValueError("Invalid numerical field " + field)
    targets = [r for r in rows if r["role"] != "reference"]
    write_csv(source / "held.csv", decode(source, targets))
    write_json(
        source / "held_receipt.json",
        {
            "joint_sha256": auth,
            "participants_with_held_samples": len(
                {(r["site"], r["person"]) for r in targets}
            ),
            "held_rows": len(targets),
            "held_sha256": digest(source / "held.csv"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("stage", choices=("roster", "references", "release"))
    cli.add_argument("--auth")
    args = cli.parse_args()
    project(args.source, args.model, args.stage, args.auth)
