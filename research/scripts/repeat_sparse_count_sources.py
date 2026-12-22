"""Project only the registered clocks from the original human nuclear-count experiments."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl


def dose_um(value):
    if value == 0:
        return 0.0
    number, unit = value.replace(",", ".").split()
    return float(number) * {"µM": 1.0, "μM": 1.0, "uM": 1.0, "nM": 0.001}[unit]


def krakow(path, clocks):
    book = openpyxl.load_workbook(path, read_only=True, data_only=False)
    groups = {}
    for clock in clocks:
        rows = list(book[f"{clock}h"].values)
        for start in [2, 12]:
            if [rows[start + j][1] for j in range(3)] != [
                "Temperature",
                "Calcitriol",
                "Gemcitabine",
            ]:
                raise ValueError("Kraków raw header changed")
            for col in range(2, len(rows[start])):
                if rows[start][col] is None:
                    continue
                temperature = float(str(rows[start][col]).split()[0])
                calc = dose_um(rows[start + 1][col])
                dose = dose_um(rows[start + 2][col])
                series = f"{temperature:g}C-{calc*1000:g}nM-calcitriol"
                for i in range(4):
                    row = start + 3 + i
                    if rows[row][1] != f"Repetition {i+1}":
                        raise ValueError("Missing physical experiment index")
                    count = rows[row][col]
                    if not (clock == 72 and count is None) and (
                        not isinstance(count, (int, float))
                        or not np.isfinite(count)
                        or count < 0
                        or int(count) != count
                    ):
                        raise ValueError(
                            "Expected absolute nuclear counts in the original raw block"
                        )
                    key = (series, dose, i)
                    case = groups.setdefault(
                        key,
                        {
                            "site": "Kraków",
                            "plate": series,
                            "line": "PANC-1",
                            "drug": "Gemcitabine",
                            "dose": dose,
                            "well": f"condition-{rows[start-1][col]}",
                            "acquisition": f"experiment-{i+1}",
                            "fields": "pooled fields",
                            "temperature_c": temperature,
                            "calcitriol_nM": 1000 * calc,
                        },
                    )
                    if f"count{clock}" in case:
                        raise ValueError("Duplicated experimental observations")
                    case[f"count{clock}"] = count
    book.close()
    return list(groups.values())


def fields_at(path, clocks):
    eligible_minutes = {60 * clock for clock in clocks}
    measured = defaultdict(dict)
    with path.open() as stream:
        for record in csv.DictReader(stream):
            minutes = float(record["elapsed_minutes"])
            if minutes not in eligible_minutes:
                continue
            if record["Drug2"].lower() not in ("none", "na", ""):
                raise ValueError("Single-agent source contains a second compound")
            # Count nuclear mask instances, including extra nuclei in segmented multinucleate cells.
            if record["n"] in ("", "NA"):
                continue
            n_cells = float(record["n"])
            if n_cells and record["Cell_NR_count_nuclei"] in ("", "NA"):
                continue
            mean_nuclei = float(record["Cell_NR_count_nuclei"]) if n_cells else 0.0
            total = n_cells * mean_nuclei
            if (
                not np.isfinite(total)
                or n_cells < 0
                or abs(total - round(total)) > 1.0e-6
            ):
                raise ValueError("Nuclear instances do not reconstruct an integer")
            dose = float(record["Drug1Concentration"]) / 1000
            subject = (record["plateID"], record["well"], record["Drug1"], dose)
            clock = int(minutes / 60)
            field = record["field"]
            values = measured[subject, clock]
            if field in values:
                raise ValueError("Duplicated physical microscope field")
            values[field] = round(total)
    return measured


def group_histories(measured, clocks, cell_line):
    for subject in sorted({s for s, _ in measured}):
        plate, well, drug, dose = subject
        by_time = [measured.get((subject, clock), {}) for clock in clocks]
        fields = sorted(set.intersection(*(set(v) for v in by_time)))
        if not fields:
            continue
        yield {
            "site": "Oregon",
            "plate": plate,
            "line": cell_line,
            "drug": drug,
            "dose": dose,
            "well": well,
            "acquisition": plate,
            "fields": "|".join(fields),
            "temperature_c": None,
            "calcitriol_nM": None,
            **{
                f"count{clock}": sum(v[i] for i in fields)
                for clock, v in zip(clocks, by_time, strict=True)
            },
        }


def prefix(root):
    clocks = [24, 48]
    source = root / "source_sealed"
    rows = krakow(source / "nucleus_counts_JuliStage_PANC-1.xlsx", clocks)
    for folder, line in [("21MT1", "21MT1"), ("MDAMB", "MDA-MB-157")]:
        files = sorted((source / "Heiser/data" / folder).glob("*.csv"))
        if len(files) != 8:
            raise ValueError(f"Expected eight {line} plates")
        for file in files:
            rows.extend(group_histories(fields_at(file, clocks), clocks, line))
    write_rows(root / "early_nuclear_counts.csv", rows)
    return rows


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


FIELDS = ("site", "plate", "line", "drug", "dose")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def group_key(row):
    return tuple(str(row[k]) for k in FIELDS[:-1]) + (float(row["dose"]),)


def verify_forecast_field(root, run, early):
    receipt = json.loads((run / "f20_joint_numeric_seal.json").read_text())
    for key, name in [
        ("source_registry_sha256", "frozen_source_registry.json"),
        ("early_sha256", "early_nuclear_counts.csv"),
    ]:
        if receipt[key] != digest(root / name):
            raise ValueError(f"Original {name} has changed")
    for key, h in receipt["files"].items():
        p = (run / key).resolve()
        if not p.is_relative_to(run.resolve()) or digest(p) != h:
            raise ValueError("Forecast seal no longer verifies")
    fname = receipt["forecast"]
    if fname not in receipt["files"]:
        raise ValueError("Joint point forecasts were not sealed")
    with np.load(run / fname, allow_pickle=False) as bank:
        names = bank["names"].tolist()
        pred = bank["values"]
        groups = [
            group_key(dict(zip(FIELDS, vs, strict=True)))
            for vs in zip(*(bank[k] for k in FIELDS), strict=True)
        ]
    if (
        len(set(groups)) != len(groups)
        or len(set(names)) != len(names)
        or len(names) < 2
        or receipt["nominee"] not in names
        or pred.shape != (len(names), len(groups))
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Incomplete frozen predictions")
    expected = {group_key(v) for v in early}
    if {group[0] for group in expected if group[-1] > 0} != {"Kraków", "Oregon"}:
        raise ValueError("Both original laboratory rosters are required")
    effective = set(groups)
    if {k for k in expected if k[-1] > 0} != {
        k for k in effective if k[-1] > 0
    } or effective - expected:
        raise ValueError("The two-site positive-dose roster differs")
    return receipt


def release(root, run):
    with (root / "early_nuclear_counts.csv").open() as stream:
        early = list(csv.DictReader(stream))
    receipt = verify_forecast_field(root, run, early)
    registry = json.loads((root / "frozen_source_registry.json").read_text())
    for name, h in registry["pinned_files"].items():
        if digest(root / name) != h:
            raise ValueError(f"Original raw file changed: {name}")
    source = root / "source_sealed"
    kr = {}
    for v in krakow(source / "nucleus_counts_JuliStage_PANC-1.xlsx", [72]):
        kr[group_key(v), v["well"], v["acquisition"]] = v["count72"]
    other = {}
    for folder in ("21MT1", "MDAMB"):
        for p in (source / "Heiser/data" / folder).glob("*.csv"):
            h = fields_at(p, {72})
            if other.keys() & h.keys():
                raise ValueError("Overlapping raw plate/well identities")
            other.update(h)
    late = []
    for row in early:
        if row["site"] == "Kraków":
            count = kr.get((group_key(row), row["well"], row["acquisition"]))
        elif row["site"] == "Oregon":
            subject = (row["plate"], row["well"], row["drug"], float(row["dose"]))
            available = other.get((subject, 72), {})
            observed = row["fields"].split("|")
            count = (
                sum(available[f] for f in observed)
                if all(f in available for f in observed)
                else None
            )
        else:
            raise ValueError("Unknown assay")
        late.append(
            {
                **row,
                "count72": count,
                "target_status": (
                    "complete"
                    if count is not None
                    else "missing registered fields or source measurement"
                ),
            }
        )
    write_rows(root / "late_nuclear_counts.csv", late)
    audit = {
        "nominee": receipt["nominee"],
        "joint_forecast_sha256": digest(run / "f20_joint_numeric_seal.json"),
        "early": digest(root / "early_nuclear_counts.csv"),
        "late": digest(root / "late_nuclear_counts.csv"),
        "rows": len(late),
        "available": sum(v["count72"] is not None for v in late),
    }
    (root / "f20_physical_release.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--release", type=Path)
    args = parser.parse_args()
    if args.release:
        release(args.stage, args.release)
    else:
        rows = prefix(args.stage)
        print("Physical histories", len(rows))
