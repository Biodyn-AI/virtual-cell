"""Score fixed-to-live transfer of drug-specific accumulation relative to vehicle."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from hms48_source import FIXED, archive_rows, matched_counts


def match_dose(condition, available):
    name, target_dose = condition
    close = [k for k in available if k[0] == name and abs(math.log(k[1]/target_dose)) <= math.log(1.01)]
    if len(close) > 1:
        raise ValueError(f"Ambiguous dose for {condition}")
    return close[0] if close else None


def fixed_counts(raw):
    drug_counts, field_qc, previous_images = {}, {}, set()
    for hour, (accession,screen) in FIXED.items():
        by_drug = defaultdict(Counter)
        vehicle_rows, signatures, images = 0, set(), set()
        for row in archive_rows(raw, accession, screen):
            key = (row["DrugName"], float(row["Conc"]))
            by_drug[key][row["well"], int(row["Field"])] += 1
            if key == ("DMSO", 0.):
                vehicle_rows += 1
                # X and Y are identical in this release. The area, DNA and image
                # identifier jointly distinguish masks even with rounded coordinates.
                signatures.add((row["URL"], row["X"], row["Area"], row["IntDAPI"]))
                images.add(row["URL"])
        field_qc[hour] = {"vehicle_rows":vehicle_rows, "distinct_vehicle_mask_signatures":len(signatures),
                          "distinct_vehicle_image_ids":len(images),
                          "image_ids_seen_at_prior_harvests":len(previous_images & images)}
        previous_images.update(images)
        drug_counts[hour] = by_drug
    rates = {}
    for cond, rec in drug_counts[24].items():
        other = drug_counts[48][cond]
        shared = set(rec) & set(other)
        if not shared:
            continue
        wells, fold = matched_counts(rec, other, shared)
        rates[cond] = {"counts": wells, "field_n": len(shared), "growth":fold}
    return rates, field_qc, drug_counts


def time_ratio(plates, start=24, end=48):
    at_start, at_end = [], []
    for visits in plates.values():
        hours = sorted(visits)
        if min(hours) > start or max(hours) < end:
            raise ValueError("Missing a required two-sided acquisition bracket")
        means = [mean(mean(samples) for samples in visits[h].values()) for h in hours]
        for target, group in [(start,at_start),(end,at_end)]:
            group.append(float(np.interp(target, hours, means)))
    denom, numer = mean(at_start), mean(at_end)
    return numer / denom if min(numer,denom) > 0 else None


def live_counts(raw, accession, screen, start=24, end=48):
    grouped = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    for row in archive_rows(raw, accession, screen):
        name = row["Small Molecule Name"]
        if not name:
            continue
        # The two deposits use the INN and the brand name for the same compound.
        if name == "Taxol":
            name = "Paclitaxel"
        key = (name,float(row["Small Mol Concentration (uM)"]))
        grouped[key][row["Assay Plate"]][float(row["Time Point (hr)"])][row["Assay Well"]].append(
            float(row["Relative Cell Count"]))
    return {key:time_ratio(plates, start, end) for key,plates in grouped.items()}


def score(raw):
    rates, qc, _ = fixed_counts(raw)
    vehicle = rates[("DMSO",0.)]["growth"]
    live = {s:live_counts(raw,a,s) for a,s in [(1408,20309),(1409,20310),(1410,20311)]}
    records, exclusions = [], []
    for cond, summary in sorted(rates.items()):
        if cond[0] == "DMSO":
            continue
        ratio = summary["growth"]/vehicle
        matches = {s:match_dose(cond, live[s]) for s in live}
        if not all(k and live[s][k] is not None for s,k in matches.items()):
            exclusions.append({"compound":cond[0], "uM":cond[1]})
            continue
        change = {s:math.log2(live[s][k]) for s,k in matches.items()}
        for s,value in change.items():
            donor = mean(v for study,v in change.items() if study != s)
            records.append({"screen":s,"compound":cond[0],"fixed_uM":cond[1],"live_uM":matches[s][1],
                            "fields":summary["field_n"],"fixed_absolute_fold":summary["growth"],
                            "observed_log2_change": value, "fixed_log2_change": math.log2(ratio),
                            "other_live_log2_change": donor, "absolute_error": {
                                "fixed":abs(math.log2(ratio)-value),"persistence":abs(value),"other_live":abs(donor-value)}})
    def aggregate(group):
        by_compound = {c:[r for r in group if r["compound"] == c] for c in sorted({r["compound"] for r in group})}
        return {method: mean(mean(r["absolute_error"][method] for r in dose_rows)
                             for dose_rows in by_compound.values()) for method in ["fixed","persistence","other_live"]}
    return {"matched_doses":len(records)//3, "excluded_fixed_doses":exclusions, "records":records,
            "vehicle_mask_qc":qc, "held_recording_balanced_mae":{s:aggregate([r for r in records if r["screen"] == s]) for s in live},
            "balanced_mae":aggregate(records),
            "by_drug_mae": {c:aggregate([r for r in records if r["compound"] == c]) for c in sorted({r["compound"] for r in records})},
            "leave_drug_out_mae":{c:aggregate([r for r in records if r["compound"] != c]) for c in sorted({r["compound"] for r in records})}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(score(args.raw), sort_keys=True, indent=2) + "\n")
