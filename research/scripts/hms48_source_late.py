"""Transfer independent 48–72 h fixed dose responses with a 24–48 h calibration."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from hms48_source_transfer import fixed_counts, live_counts, match_dose


def unpaired_fold(early, late):
    groups = []
    for fields in (early,late):
        groups.extend([{n for well,n in fields if well == w} for w in {well for well,n in fields}])
    shared = set.intersection(*groups)
    if not shared:
        raise ValueError("No common field index across wells")
    logs = []
    for counts in (early,late):
        wells = {w for w,n in counts}
        totals = [sum(counts[w,n] for n in shared) for w in wells]
        logs.append(mean(map(math.log, totals)))
    return math.exp(logs[1] - logs[0])


def balanced_origin_slope(records):
    drugs = {r["compound"] for r in records}
    cross, total = 0., 0.
    for drug in sorted(drugs):
        group = [r for r in records if r["compound"] == drug]
        cross += mean(r["fixed_log2_change"] * r["observed_log2_change"] for r in group)
        total += mean(r["fixed_log2_change"] ** 2 for r in group)
    return cross/total


def evaluate(raw, early):
    slope = balanced_origin_slope(early["records"])
    _, _, fixed = fixed_counts(raw)
    donor_rate = {k:unpaired_fold(fixed[48][k], v) for k,v in fixed[72].items()}
    vehicle = donor_rate[("DMSO",0.)]
    live = {s:live_counts(raw,a,s,48,72) for a,s in [(1408,20309),(1409,20310),(1410,20311)]}
    source = {(r["compound"],r["fixed_uM"],r["screen"]):r for r in early["records"]}
    predictions, exclusions = [], []
    for key, fold in sorted(donor_rate.items()):
        if (*key,20309) not in source:
            continue
        matches = {s:match_dose(key, stage) for s,stage in live.items()}
        if not all(k and live[s][k] is not None for s,k in matches.items()):
            exclusions.append({"compound":key[0],"uM":key[1],"cause":"missing or nonpositive endpoint"})
            continue
        observed = {s:math.log2(live[s][k]) for s,k in matches.items()}
        fixed_ratio = math.log2(fold / vehicle)
        for s,y in observed.items():
            methods = {"external_fixed": fixed_ratio, "calibrated_external_fixed": slope*fixed_ratio,
                       "persistence": 0., "own_earlier_interval": source[*key,s]["observed_log2_change"],
                       "other_live_recordings": mean(v for study,v in observed.items() if study != s)}
            predictions.append({"screen":s,"compound":key[0],"uM":key[1],"observed":y,"predicted":methods,
                                "abs_error":{k:abs(p-y) for k,p in methods.items()}})
    def score(rows):
        drugs = sorted({r["compound"] for r in rows})
        return {k:mean(mean(r["abs_error"][k] for r in rows if r["compound"] == d) for d in drugs)
                for k in rows[0]["abs_error"]}
    return {"slope_from_earlier_time":slope,"matched_early_doses":early["matched_doses"],
            "late_exclusions":exclusions,"scored_doses":len(predictions)//3,"balanced_mae":score(predictions),
            "by_recording":{s:score([r for r in predictions if r["screen"] == s]) for s in live},
            "by_compound":{d:score([r for r in predictions if r["compound"] == d])
                           for d in sorted({r["compound"] for r in predictions})},
            "rows":predictions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("early", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.raw, json.loads(args.early.read_text())),
                                      indent=2, sort_keys=True) + "\n")
