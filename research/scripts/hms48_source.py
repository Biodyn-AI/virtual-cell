"""Compare deposited Harvard field-level CycIF, live count and Dye Drop measurements."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


FIXED = {24: (1403, 20304), 48: (1405, 20306), 72: (1407, 20308)}
GEOMETRIC_QUANTILES = [0., .01, .5, .99, 1.]


def archive_rows(raw, accession, screen):
    with tarfile.open(raw / f"LDS-{accession}.tar.gz") as archive:
        with archive.extractfile(f"LDS-{accession}/Data/{screen}.txt") as member:
            yield from csv.DictReader(io.TextIOWrapper(member, encoding="utf-8"), delimiter="\t")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixed_plate(raw, accession, screen):
    fields, images = Counter(), defaultdict(set)
    dna, x, y = defaultdict(list), [], []
    rows = 0
    coords = defaultdict(list)
    for row in archive_rows(raw, accession, screen):
        rows += 1
        drug = row["DrugName"]
        if drug == "DMSO" or (drug == "Palbociclib" and float(row["Conc"]) == 1.):
            dna[drug].append(float(row["IntDAPI"]))
        if drug == "DMSO":
            field = (row["well"], int(row["Field"]))
            fields[field] += 1
            images[field].add(row["URL"])
            x.append(float(row["X"]))
            y.append(float(row["Y"]))
            coords[field].append((x[-1], y[-1]))
    if not fields or not dna["Palbociclib"]:
        raise ValueError(f"Expected both vehicle and palbociclib controls in {screen}")
    return fields, dna, coords, {
        "screen": screen, "all_row_count": rows, "dmso_well_field_count": len(fields),
        "dmso_nuclei": sum(fields.values()), "distinct_omero_links": len(set.union(*images.values())),
        "dmso_counts_by_field": {f"{w}_{n}": v for (w,n), v in sorted(fields.items())},
        "x_quantiles": np.quantile(x, GEOMETRIC_QUANTILES).tolist(),
        "y_quantiles": np.quantile(y, GEOMETRIC_QUANTILES).tolist(),
        "fraction_x_equals_y": float(np.mean(np.array(x) == np.array(y))),
    }


def matched_counts(early, late, shared):
    counts = defaultdict(lambda: [0, 0])
    for key in sorted(shared):
        counts[key[0]][0] += early[key]
        counts[key[0]][1] += late[key]
    if not counts or any(min(pair) <= 0 for pair in counts.values()):
        raise ValueError("Missing positive counts in shared fields")
    fold = math.exp(np.mean([math.log(y/x) for x,y in counts.values()]))
    return dict(counts), fold


def dna_mode(values):
    logs = np.log2([d for d in values if math.isfinite(d) and d > 0])
    lo, hi = np.quantile(logs, [.01, .99])
    hist, edges = np.histogram(logs, bins=160, range=(lo, hi))
    # A symmetric 5-bin smoother stabilizes the peak against histogram phase.
    peak = np.argmax(np.convolve(hist, [1, 2, 3, 2, 1], mode="same"))
    return float(2 ** ((edges[peak] + edges[peak+1]) / 2))


def dna_bands(values, mode):
    good = [d for d in values if math.isfinite(d) and d > 0]
    counts = np.bincount(np.digitize(np.log2(np.array(good)/mode), [-.25, .25, .75, 1.25]), minlength=5)
    return {"counts": counts.tolist(), "fractions": (counts / len(good)).tolist(),
            "missing": len(values) - len(good)}


def summarize_fixed(raw):
    fields, coords, plates = {}, {}, {}
    for hour, (accession, screen) in FIXED.items():
        field, dna, xy, plate = fixed_plate(raw, accession, screen)
        fields[hour], coords[hour] = field, xy
        mode = dna_mode(dna["Palbociclib"])
        plate.update(dna_2n_mode_palbo_1uM=mode, dna_vehicle_mode=dna_mode(dna["DMSO"]),
                     dna_bands={k:dna_bands(v, mode) for k,v in dna.items()})
        plates[hour] = plate
    shared = set(fields[24]) & set(fields[48])
    # A common central 1D coordinate range is interpretable even when the release duplicates X into Y.
    low = max(plate["x_quantiles"][1] for plate in plates.values())
    high = min(plate["x_quantiles"][-2] for plate in plates.values())
    central = {h:{key:sum(low <= x <= high for x,y in positions) for key,positions in xy.items()}
               for h,xy in coords.items()}
    wells, fold = matched_counts(fields[24], fields[48], shared)
    leave_one_out = {w:matched_counts(fields[24], fields[48], {k for k in shared if k[0] != w})[1]
                     for w in wells}
    _, center_fold = matched_counts(central[24], central[48], shared)
    if set(fields[48]) & set(fields[72]):
        raise ValueError("The 72-hour comparison expects distinct vehicle well positions")
    # Each time has four wells with the same field indices. Compare the marginal
    # mean log counts because assigning an arbitrary pairing could imply a false replicate.
    field_sets = [{n for (w,n) in fields[h] if w == well} for h in [48,72]
                  for well in {w for (w,n) in fields[h]}]
    field_ids = set.intersection(*field_sets)
    def counts_by_well(values):
        totals = Counter()
        for (well,field), count in values.items():
            if field in field_ids:
                totals[well] += count
        return dict(sorted(totals.items()))
    def marginal_growth(values):
        groups = {h:counts_by_well(values[h]) for h in [48,72]}
        mean_logs = [np.mean(np.log(list(groups[h].values()))) for h in [48,72]]
        return groups, math.exp(mean_logs[1] - mean_logs[0])
    marginal, late = marginal_growth(fields)
    _, central_late = marginal_growth(central)
    intervals = {"24_48":{"per_well_counts": wells, "geomean_fold": fold,
                          "fold_without_each_well": leave_one_out, "central_x_fold": center_fold},
                 "48_72":{"unpaired_per_well_counts": marginal, "geomean_fold": late,
                          "central_x_fold": central_late, "common_field_ids": sorted(field_ids)}}
    return {"plates": plates, "24_48_common_fields": sorted([list(k) for k in shared]), "intervals": intervals,
            "central_x_range": [low, high], "72h_continuation_abs_log2_error": abs(math.log2(fold/late))}


def transport(fold, reference):
    def load(stem):
        with gzip.open(reference / f"hms_vehicle_growth_{stem}.json.gz", "rt") as stream:
            return json.load(stream)
    origins = load("prefix")["recordings"]
    outcomes = load("observed48")["recordings"]
    comparisons = load("score48")["methods"]
    rows = {}
    for rec, record in sorted(origins.items()):
        t, n = record["hours"][-1], record["counts"][-1]
        observed = outcomes[rec]["observed"][-1]
        pred = n * fold ** ((48-t) / 24.)
        rows[rec] = {"last_hour": t, "last_count": n, "predicted_count": pred, "observed": observed,
                     "abs_log2_error": abs(math.log2(pred/observed)), "observed_fold": observed/n}
    return {"by_recording": rows, "mean_abs_log2_error": float(np.mean([v["abs_log2_error"] for v in rows.values()])),
            "reference_endpoint_log2_mae": {k:v["endpoint_log2_mae"] for k,v in comparisons.items()}}


def export_audit(raw, accession, screen):
    def key(row):
        return (row["Assay Plate"], row["Assay Well"], float(row["Time Point (hr)"]),
                float(row["Small Mol Concentration (uM)"]), int(float(row["Total Cell Count After Treatment"])))
    tsv = Counter(key(r) for r in archive_rows(raw, accession, screen))
    workbook_path, = raw.glob(f"Screen{screen}_*.xlsx")
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    rows = workbook["Data"].values
    headers = next(rows)
    xlsx = Counter(key(dict(zip(headers,r))) for r in rows)
    workbook.close()
    groups = Counter()
    for obs, multiplicity in tsv.items():
        groups[obs[:3]] += multiplicity
    return {"rows_tsv": tsv.total(), "rows_xlsx": xlsx.total(), "xlsx_only_rows": (xlsx-tsv).total(),
            "tsv_only_rows": (tsv-xlsx).total(), "by_plate_well_time_multiplicity": dict(Counter(groups.values()))}


def dye_drop(raw):
    workbook = load_workbook(raw / "41467_2022_34536_MOESM8_ESM.xlsx", read_only=True, data_only=True)
    rows = workbook["Fig 1a"].values
    headers = next(rows)
    grouped = defaultdict(list)
    for values in rows:
        r = dict(zip(headers, values))
        if r["CellLine"] == "MCF10A-H2B-mCherry" and r["pert_type"] == "ctl_vehicle" and r["Time"] == 24:
            assert r["NucleiCount"] == r["Cellcount"] + r["DeadCount"]
            grouped[(r["Barcode"],r["ImageType"])].append((r["Cellcount"],r["DeadCount"]))
    workbook.close()
    plates = {}
    for (plate, image), values in sorted(grouped.items()):
        live, dead = np.sum(values, axis=0).tolist()
        plates[plate] = {"image_type": image, "wells": len(values), "live": live, "dead": dead,
                         "dead_fraction": dead/(dead+live)}
    return plates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixed = summarize_fixed(args.raw)
    audits = {screen:export_audit(args.raw, accession, screen)
              for accession,screen in [(1408,20309),(1409,20310),(1410,20311)]}
    used = list(args.raw.glob("LDS-*.tar.gz")) + list(args.raw.glob("Screen203*_*.xlsx"))
    used += [args.raw / "41467_2022_34536_MOESM8_ESM.xlsx"]
    used += [args.reference / f"hms_vehicle_growth_{n}.json.gz" for n in ("prefix","observed48","score48")]
    payload = {"fixed": fixed, "historical_transport": transport(fixed["intervals"]["24_48"]["geomean_fold"], args.reference),
               "rolling_exports": audits, "dye_drop_24h": dye_drop(args.raw),
               "sha256": {p.name:digest(p) for p in sorted(used)}}
    args.output.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
