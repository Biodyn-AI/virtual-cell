"""Predict medium concentration by testing reference-transfer rules at the last available clock."""
import argparse
import csv
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean

DIGESTS = {"hepg2":"fac8d5fa9c8b5447d62432de5272a9e006e8ff8e8be7a970035b07f4170b98db",
           "huh7":"d4aa5bf0c84422155c5e4b9b88edca38a30292d8b4a156b937c87b5355308370"}
WINDOWS = [(0,0,0),(20,26,23),(44,50,48),(69,88,78),(136,150,144)]


def candidates(target, donor, early_hours, future_hour, donor_future):
    if (not target or len(target) != len(donor) or len(target) != len(early_hours)
            or not all(isfinite(x) for x in [*target,*donor,*early_hours,future_hour,donor_future])
            or not all(a < b for a,b in zip(early_hours, [*early_hours[1:],future_hour]))):
        raise ValueError("Need matched, finite early measurements followed by a strictly later target")
    last = target[-1]
    xbar = mean(early_hours)
    denom = sum((x-xbar)**2 for x in early_hours)
    slope = sum((x-xbar)*(y-mean(target)) for x,y in zip(early_hours,target)) / denom if denom else 0.
    delta = donor_future - donor[-1]
    levels = {
        "persistence":last, "linear":mean(target) + slope*(future_hour-xbar),
        "control":donor_future, "initial_offset":donor_future+target[0]-donor[0],
        "last_offset":last+delta, "mean_offset":donor_future+mean(a-b for a,b in zip(target,donor)),
        "fraction_left":last*donor_future/donor[-1] if 0 <= donor_future < donor[-1] else last+delta,
    }
    return {k:max(0.,v) for k,v in levels.items()}


def adaptive(target, donor, early_hours, future_hour, donor_future):
    if len(target) < 2:
        raise ValueError("At least two early measurements are needed for local validation")
    validation = candidates(target[:-1],donor[:-1],early_hours[:-1],early_hours[-1],donor[-1])
    allowance = max(.02,.05*abs(target[-1]))
    weights = {k:1/((target[-1]-v)**2 + allowance**2) for k,v in validation.items()}
    total = sum(weights.values())
    weights = {k:w/total for k,w in weights.items()}
    forecasts = candidates(target,donor,early_hours,future_hour,donor_future)
    average = mean(forecasts.values())
    forecasts["local_validation"] = sum(forecasts[k]*w for k,w in weights.items())
    forecasts["equal_mix"] = average
    return forecasts,weights


def nearest(times, window):
    left,right,anchor = window
    return min((x for x in times if left <= x <= right),key=lambda x:(abs(x-anchor),x),default=None)


def tables(directory):
    cultures = {}
    for cell, expected in DIGESTS.items():
        path = directory / (cell+"-serialized.txt")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Changed author file " + str(path))
        keyed = {}
        with path.open() as handle:
            for row in csv.DictReader(handle,delimiter="\t"):
                # The authors store some unmeasured samples as literal NaN.
                if row["value"].strip().lower() in ("", "nan", "na"):
                    continue
                keyed.setdefault((row["condition"],row["met"]),{}).setdefault(float(row["time"]),[]).append(row["value"])
        cultures[cell] = keyed
    return cultures


def mM(values):
    v = [float(x)/1000 for x in values]
    if not all(isfinite(x) for x in v):
        raise ValueError("Nonfinite stored concentration in eligible panel")
    return mean(v)


def freeze(cultures):
    rows = []
    exclusions = []
    for cell,panel in cultures.items():
        for treatment in ("0","22"):
            for nutrient in sorted({m for c,m in panel if c == treatment}):
                receiver = panel[treatment,nutrient]
                control = panel.get(("6",nutrient),{})
                pairs = [(nearest(receiver,w),nearest(control,w)) for w in WINDOWS[:3]]
                pairs = [(a,b) for a,b in pairs if a is not None and b is not None]
                for label,window in zip(("day3","day6"),WINDOWS[3:]):
                    recipient_time,control_time = nearest(receiver,window),nearest(control,window)
                    if len(pairs)<2 or pairs[0]!=(0.,0.) or recipient_time is None or control_time is None:
                        exclusions.append([cell,treatment,nutrient,label])
                        continue
                    predicted,weights = adaptive([mM(receiver[a]) for a,_ in pairs], [mM(control[b]) for _,b in pairs],
                                                  [a for a,_ in pairs],recipient_time,mM(control[control_time]))
                    rows.append(dict(cell=cell,glucose=treatment,nutrient=nutrient,horizon=label,
                                     early_pairs=pairs,recipient_time=recipient_time,control_time=control_time,
                                     predictions=predicted,weights=weights))
    return {"rows":rows,"excluded":exclusions,"source_sha256":DIGESTS}


def score(rows,cultures):
    for r in rows:
        r["observed_mM"] = mM(cultures[r["cell"]][r["glucose"],r["nutrient"]][r["recipient_time"]])
    output = {}
    for scope in ("panel","without_glucose"):
        agg = {}
        for horizon in ("day3","day6"):
            arms = {}
            for condition in sorted({(r["cell"],r["glucose"]) for r in rows}):
                include = [r for r in rows if (r["cell"],r["glucose"]) == condition and r["horizon"] == horizon
                           and (scope=="panel" or r["nutrient"]!="Glucose")]
                arms["_".join(condition)] = {"n":len(include),"MAE_mM":{method:mean(abs(r["predictions"][method] - r["observed_mM"]) for r in include)
                                                          for method in include[0]["predictions"]}}
            agg[horizon] = {"arms":arms,"equal_arm_mae_mM":{k:mean(a["MAE_mM"][k] for a in arms.values())
                                                            for k in next(iter(arms.values()))["MAE_mM"]}}
        output[scope]=agg
    return {"summary":output,"rows":rows}


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","score"))
    cli.add_argument("directory",type=Path)
    cli.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    args=cli.parse_args()
    data=tables(args.directory)
    frozen=args.results/"exchange_liver_frozen.json.gz"
    if args.mode=="freeze":
        path=frozen
        report=freeze(data)
    else:
        path=args.results/"exchange_liver_external_scores.json.gz"
        report=score(json.loads(gzip.decompress(frozen.read_bytes()))["rows"],data)
        report["frozen_sha256"]=hashlib.sha256(frozen.read_bytes()).hexdigest()
    path.write_bytes(gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False).encode(),mtime=0))
