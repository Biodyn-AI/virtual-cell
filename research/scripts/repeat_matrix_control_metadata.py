"""Join registered dose axes to disjoint single-agent rows and plate references without reading combination outcomes."""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_data import KEY, matrices


def positive(row, side):
    n = row["NSC" + side]
    v = row["CONC" + side]
    if n and v and float(v) > 0:
        return n, float(v), row["CONCUNIT" + side], row["SAMPLE" + side]
    return None


def single_agent(row, axes):
    if sum(x is not None for x in axes) != 1:
        raise ValueError("Refusing to read a combination outcome")
    axis = next(x for x in axes if x is not None)

    def number(key):
        return float(row[key]) if row[key] else np.nan

    return (*axis, number("PERCENTGROWTH"), number("CONTROLVALUE"), number("TZVALUE"))


def complete(frame, suffix, doses):
    columns = [f"{axis}{j}_{suffix}" for axis in "ab" for j in doses]
    return frame[columns].notna().all(axis=1)


def control_summary(root, destination):
    old_pairs = set()
    plates = set()
    old = {}
    needed = set()
    for site in ("1A", "FF", "FG"):
        r = pd.read_csv(root / f"{site}_roster.csv.gz", dtype=str)
        old_pairs.update(r.pair)
        for exp, p in r[["experiment", "plate"]].itertuples(index=False, name=None):
            plates.update((site, exp, v) for v in p.split("|"))
        if site != "1A":
            old[site] = r[["center", "r0", "r7"]].astype(int)
            needed.update(old[site].to_numpy().flatten())
    combos = []
    monos = []
    centers = {}
    raw = root / "source/ComboDrugGrowth_Nov2017.zip"
    with zipfile.ZipFile(raw) as z, z.open(z.namelist()[0]) as blob:
        for index, row in enumerate(csv.DictReader(io.TextIOWrapper(blob))):
            site = row["SCREENER"]
            plate = row["PLATE"]
            exp = row["STUDY"]
            line = row["CELLNAME"]
            if site not in old or row["VALID"] != "Y":
                continue
            axes = (positive(row, "1"), positive(row, "2"))
            n = sum(x is not None for x in axes)
            if n == 1:
                monos.append((site, exp, plate, line, *single_agent(row, axes)))
            elif n == 2:
                a, b = axes
                fresh = (
                    "/".join(sorted((a[0], b[0]))) not in old_pairs
                    and (site, exp, plate) not in plates
                )
                if fresh or index in needed:
                    centers[index] = (site, exp, plate, line, a, b)
                if fresh:
                    combos.append(
                        (site, exp, plate, line, a[0], b[0], a[1], b[1], index)
                    )
    fresh = pd.DataFrame.from_records(combos, columns=[*KEY, "a", "b", "record"])
    physical = ["site", "exp", "plate", "line"]
    axis = ["agent", "dose", "unit", "sample"]
    singles = pd.DataFrame.from_records(
        monos, columns=[*physical, *axis, "growth", "vehicle", "tz"]
    )
    summary = {}
    exact = singles.groupby(physical + axis, sort=False).growth.agg(["median", "size"])
    experiment = singles.groupby(
        ["site", "exp", "line", *axis], sort=False
    ).growth.median()
    reference = singles.groupby(physical, sort=False)[["vehicle", "tz"]].median()
    counts = singles.groupby(physical, sort=False)[["vehicle", "tz"]].nunique()
    destination.mkdir(exist_ok=True, parents=True)
    for site, r in old.items():
        selected = matrices(fresh[fresh.site.eq(site)])
        for label, table in [("released", r), ("unused_pair_and_plate", selected)]:
            records = []
            for i, lo, hi in table[["center", "r0", "r7"]].itertuples(
                index=False, name=None
            ):
                center = centers[i]
                key = center[:4]
                record = {"center_record": i}
                for j, name in enumerate(("a", "b")):
                    for d, k in enumerate((lo, i, hi)):
                        dose = centers[k][4 + j]
                        ident = (*key, *dose)
                        local = exact.loc[ident] if ident in exact.index else None
                        record[name + str(d) + "_plate"] = (
                            local["median"] if local is not None else np.nan
                        )
                        record[name + str(d) + "_plate_records"] = (
                            int(local["size"]) if local is not None else 0
                        )
                        record[name + str(d) + "_study"] = experiment.get(
                            (key[0], key[1], key[3], *dose), np.nan
                        )
                if key in reference.index:
                    for f in ("vehicle", "tz"):
                        record[f] = reference.loc[key, f]
                        record[f + "_distinct"] = counts.loc[key, f]
                records.append(record)
            out = pd.DataFrame.from_records(records)
            for f in ("vehicle", "tz"):
                if f not in out:
                    out[f] = np.nan
                    out[f + "_distinct"] = 0
            out.to_csv(destination / f"{site}_{label}_context.csv.gz", index=False)
            summary[site + "/" + label] = {
                "matrices": len(out),
                "both_central_monotherapies_same_plate": int(
                    complete(out, "plate", [1]).sum()
                ),
                "all_six_monotherapies_same_plate": int(
                    complete(out, "plate", range(3)).sum()
                ),
                "both_central_monotherapies_same_experiment": int(
                    complete(out, "study", [1]).sum()
                ),
                "all_six_monotherapies_same_experiment": int(
                    complete(out, "study", range(3)).sum()
                ),
                "matrices_with_vehicle_and_timezero_from_same_plate_singles": int(
                    out[["vehicle", "tz"]].notna().all(axis=1).sum()
                ),
                "matrices_with_unique_plate_reference_pair": int(
                    out[["vehicle_distinct", "tz_distinct"]].eq(1).all(axis=1).sum()
                ),
                "matrices_with_duplicated_same_plate_singles": int(
                    out[
                        [
                            a + str(i) + "_plate_records"
                            for a in ("a", "b")
                            for i in range(3)
                        ]
                    ]
                    .gt(1)
                    .any(axis=1)
                    .sum()
                ),
            }
    return {
        "dose_match": "physical site, study, plate, line, NSC, lot, dose and concentration unit; fallback removes only physical plate",
        "single_agent_assay_records": len(singles),
        "read_combination_responses": False,
        "cohorts": summary,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("destination", type=Path)
    a = cli.parse_args()
    res = control_summary(a.matrix, a.destination)
    (a.destination / "coverage.json").write_text(json.dumps(res, indent=2) + "\n")
