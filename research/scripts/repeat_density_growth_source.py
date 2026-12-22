"""Project only requested clocks from the two original untreated-density studies."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

EARLY = (0, 12, 24, 36, 48)
PLATES = {
    "BT_474_Nseed5_5_30wflags.xls": ("2018-05-30", 5),
    "BT_474_Nseed2_7_1wflags.xls": ("2018-07-01", 2),
    "BT_474_Nseed10_7_12wflags.xls": ("2018-07-12", 10),
    "BT_474_Nseed67_30wflags.xls": ("2018-07-30", 6),
    "BT_474_Nseed15802wflags.xls": ("2018-08-02", 15),
    "BT-474_Nseed12_8_16wflags.xls": ("2018-08-16", 12),
    "BT-474_Nseed8_8_16wflags.xls": ("2018-08-16", 8),
    "BT-474_Nseed_large.xls": ("2018-08-16", None),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assigned_rows(times, clocks):
    # The author workbooks end the uninterrupted time sequence with annotations.
    # Ignore all retrospective flags, even when a flag numerically resembles an hour.
    elapsed = {}
    previous = -1
    for row, time in enumerate(times[1:], 1):
        if (
            not isinstance(time, (int, float))
            or not math.isfinite(time)
            or time <= previous
        ):
            break
        previous = time
        for clock in clocks:
            if abs(time - clock) <= 0.5:
                if clock in elapsed:
                    raise ValueError(f"Ambiguous source time for hour {clock}")
                elapsed[clock] = row
    return elapsed


def physical_record(site, plate, line, day, well, state):
    key = json.dumps(
        [site, plate, line, well], separators=(",", ":"), ensure_ascii=False
    )
    return {
        "group_id": hashlib.sha256(key.encode()).hexdigest()[:24],
        "site": site,
        "plate": plate,
        "line": line,
        "drug": "untreated",
        "dose": 0.0,
        "state": state,
        "acquisition": day,
        "well": well,
        "physical_members": 1,
        "role": "primary",
    }


def count(value):
    if value in ("", None):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    if number < 0:
        raise ValueError("Negative original nuclear count")
    return number


def livecell_records(line, values, clocks):
    wells = defaultdict(dict)
    for name in values:
        match = re.fullmatch(r"([A-H]\d+)-(\d+)_(\d{6})_(\d{4})\.png", name)
        if not match:
            raise ValueError(f"Unrecognized image identifier {name}")
        well, field, date, time = match.groups()
        stamp = datetime.strptime(date + time, "%y%m%d%H%M")
        wells[well + "-" + field][stamp] = name
    start = min(min(stamps) for stamps in wells.values())
    day = str(start.date())
    records = []
    for label, indices in sorted(wells.items()):
        record = physical_record(
            "Sartorius-LIVECell", day, line, day, label, "density-unreported"
        )
        for clock in clocks:
            names = [
                name
                for time, name in indices.items()
                if (time - start).total_seconds() == clock * 3600
            ]
            if len(names) > 1:
                raise ValueError("Multiple source frames at one scheduled hour")
            record[f"count{clock}"] = count(values[names[0]]) if names else None
        records.append(record)
    return records


def austin_records(source, clocks):
    wheel = next((source / "runtime").glob("xlrd-2.0.2-*.whl"))
    sys.path.insert(0, str(wheel))
    import xlrd

    original = json.loads((source / "austin/author_code.json").read_text())[
        "code/load_BT474.m"
    ]
    assignments = {}
    for density in (512, 1024):
        matched = re.search(r"cell" + str(density) + r"\s*=\s*\{([^}]+)\}", original)
        for well in re.findall(r"'([A-H]\d+)'", matched.group(1)):
            if well in assignments and assignments[well] != density:
                raise ValueError("Conflicting author seeding assignments")
            assignments[well] = density
    all_records = []
    for filename, (day, common_seed) in PLATES.items():
        file = source / "austin" / filename
        book = xlrd.open_workbook(filename=str(file), on_demand=True)
        sheet = book.sheet_by_index(0)
        hours = assigned_rows(sheet.col_values(0), clocks)
        for col in range(1, sheet.ncols):
            header = str(sheet.cell_value(0, col)).strip()
            well_match = re.search(r"\b([A-H]\d{1,2})\s*$", header)
            if not well_match:
                raise ValueError(f"Unrecognized well column {filename} {col} {header}")
            well = well_match.group(1)
            seed = common_seed if common_seed is not None else assignments.get(well)
            state = "density-unreported" if seed is None else "seed-" + str(seed)
            record = physical_record(
                "Austin-Allee", file.stem, "BT-474", day, well, state
            )
            for clock in clocks:
                record[f"count{clock}"] = (
                    count(sheet.cell_value(hours[clock], col))
                    if clock in hours
                    else None
                )
            all_records.append(record)
        book.release_resources()
    return all_records


def project(stage, clocks):
    source = stage / "source"
    origins = json.loads((source / "origins.json").read_text())
    if len(origins) != 10 or any(
        digest(stage / r["path"]) != r["sha256"] for r in origins
    ):
        raise ValueError("The original instrument or workbook inputs changed")
    records = austin_records(source, clocks)
    for line in ("A172", "A549"):
        values = json.loads((source / "sartorius" / (line + ".json")).read_text())
        records.extend(livecell_records(line, values, clocks))
    if len({r["group_id"] for r in records}) != len(records):
        raise ValueError("Physical identifiers collide")
    return records


def save(path, blob):
    if path.exists() and path.read_bytes() != blob:
        raise ValueError(f"Existing frozen file differs: {path}")
    if not path.exists():
        path.write_bytes(blob)


def table(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def early(stage):
    all_rows = project(stage, EARLY)
    rows = [r for r in all_rows if all(r[f"count{h}"] is not None for h in EARLY)]
    save(stage / "early_physical.csv", table(rows))
    by_site = {}
    for site in sorted({r["site"] for r in all_rows}):
        group = [r for r in rows if r["site"] == site]
        by_site[site] = {
            "original": sum(r["site"] == site for r in all_rows),
            "eligible": len(group),
            "plates": len({r["plate"] for r in group}),
            "dates": sorted({r["acquisition"] for r in group}),
            "states": sorted({r["state"] for r in group}),
        }
    out = {
        "sites": by_site,
        "count_origin_sha256": digest(stage / "source/origins.json"),
        "roster": digest(stage / "early_physical.csv"),
        "plan_sha256": digest(stage / "plan.md"),
        "eligibility": "All five early observed; retrospective source flags and held counts excluded.",
    }
    save(stage / "early_registry.json", (json.dumps(out, indent=2) + "\n").encode())
    return out


def release(stage):
    cut_path = stage / "joint_numeric_seal.json"
    cut = json.loads(cut_path.read_text())
    required = {
        "forecasts.npz",
        "early_physical.csv",
        "early_registry.json",
        "source/origins.json",
        "plan.md",
    }
    if not required <= set(cut["files"]) or any(
        digest(stage / p) != h for p, h in cut["files"].items()
    ):
        raise ValueError("Incomplete or changed joint forecast seal")
    import numpy as np

    with (stage / "early_physical.csv").open() as stream:
        ids = [r["group_id"] for r in csv.DictReader(stream)]
    with np.load(stage / "forecasts.npz", allow_pickle=False) as bank:
        values = bank["values"]
        if (
            bank["group_id"].tolist() != ids
            or values.shape != (len(bank["names"]), len(ids))
            or not np.isfinite(values).all()
            or len(bank["names"]) < 280
            or not {"fusion/landmark/0.75", "reliability/group/0.25"}
            <= set(bank["names"])
        ):
            raise ValueError("Missing complete matched competitive forecasts")
    later = {r["group_id"]: r for r in project(stage, (72,))}
    truth = [{"group_id": key, "count72": later[key]["count72"]} for key in ids]
    save(stage / "physical_truth.csv", table(truth))
    result = {
        "joint_sha256": digest(cut_path),
        "truth_sha256": digest(stage / "physical_truth.csv"),
        "enrolled": len(ids),
        "observed": sum(r["count72"] is not None for r in truth),
    }
    save(
        stage / "physical_release.json", (json.dumps(result, indent=2) + "\n").encode()
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("action", choices=("early", "release"))
    args = cli.parse_args()
    print(
        json.dumps(early(args.stage) if args.action == "early" else release(args.stage))
    )
