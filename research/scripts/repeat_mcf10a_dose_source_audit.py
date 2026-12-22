"""Re-read F22 native GR/count projections with independent decimal-dose and repeat mapping."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(stage, released):
    data_path = stage / "source_sealed/grvalues_merged.csv"
    paths = [stage / "calibration.csv", stage / "targets.csv"]
    if released:
        receipt = json.loads((stage / "f22_physical_release.json").read_text())
        late = stage / "held_outcomes.csv"
        if digest(late) != receipt["held_outcomes_sha256"]:
            raise ValueError("Invalid released data")
        paths[1] = late
    by_id = {}
    for is_held, path in enumerate(paths):
        with path.open() as stream:
            for record in csv.DictReader(stream):
                rid = int(record["source_row"])
                if rid in by_id:
                    raise ValueError("Row used as calibration and target")
                by_id[rid] = (record, bool(is_held))
    columns = {"Center 2": "Broad", "Center 3": "DToxS", "Center 5": "NeuroLINCS"}
    grid = defaultdict(set)
    with data_path.open() as stream:
        for record in csv.DictReader(stream):
            if record["center"] in columns:
                grid[columns[record["center"]], record["agent"]].add(
                    Decimal(record["concentration"])
                )
    # Use occurrence within each identical original concentration, independent of
    # the native projector's assumed complete experiment blocks. Decimal radix
    # preserves the literal concentration before formatting at binary precision.
    seen = Counter()
    verified = Counter()
    discrepancy = defaultdict(list)
    with data_path.open() as stream:
        reader = csv.reader(stream)
        hdr = next(reader)
        index = {name: i for i, name in enumerate(hdr)}
        for rid, row in enumerate(reader, start=1):
            center = row[index["center"]]
            if center not in columns:
                continue
            site = columns[center]
            agent, literal = row[index["agent"]], row[index["concentration"]]
            amount = Decimal(literal)
            original = site, agent, amount
            seen[original] += 1
            rank = sorted(grid[site, agent]).index(amount) + 1
            held = rank % 2 == 0 and rank < len(grid[site, agent])
            target, expected_held = by_id[rid]
            if (
                held != expected_held
                or target["site"] != site
                or target["drug"] != agent
                or target["repeat"] != f"series{seen[original]}"
                or target["source_dose"] != literal
                or float(target["dose"]) != float(amount)
            ):
                raise ValueError(
                    f"Original dose assignment differs at source record {rid}"
                )
            ctrl, initial = (
                float(row[index[key]])
                for key in ("cell_count__ctrl", "cell_count__time0")
            )
            if (float(target["control"]), float(target["time0"])) != (ctrl, initial):
                raise ValueError(f"Imported control error at {rid}")
            if not held or released:
                gr, count = (
                    float(row[index[key]]) for key in ("GRvalue", "cell_count")
                )
                if (float(target["gr"]), float(target["count"])) != (gr, count):
                    raise ValueError(f"Imported native response error at {rid}")
                implied = (
                    math.expm1(
                        math.log(2)
                        * math.log(count / initial)
                        / math.log(ctrl / initial)
                    )
                    if count > 0
                    else -1
                )
                discrepancy[site].append(abs(implied - gr))
            elif "count" in target or "gr" in target:
                raise ValueError("Held observations during calibration audit")
            verified[site + "/" + ("held" if held else "calibration")] += 1
    return {
        "released": released,
        "source_sha256": digest(data_path),
        "verified": dict(sorted(verified.items())),
        "projection_sha256": {p.name: digest(p) for p in paths},
        "native_gr_vs_count_formula_max_abs": {
            s: max(a) for s, a in sorted(discrepancy.items())
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--released", action="store_true")
    args = parser.parse_args()
    print(json.dumps(read(args.stage, args.released), indent=2))
