"""Compare day-two field counts with external and withheld-well empirical forecasts."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from field_growth_forecast import empirical_forecasts, first_day
from fucci_division_forecast import fingerprint
from lineage_clock import load, save


def donors(target, fields, cohort):
    view = fields[target]
    return sorted(k for k, f in fields.items() if f["group_id"] != view["group_id"]
                  and (f["magnification"] == view["magnification"]) == (cohort == "same_condition"))


def score(prefix_path, observations, frozen, expected):
    if fingerprint(frozen) != expected:
        raise ValueError("The external count forecast changed")
    lock, prefix, obs = load(frozen), load(prefix_path), load(observations)
    if lock["prefix_sha256"] != fingerprint(prefix_path) or obs["prefix_sha256"] != fingerprint(prefix_path):
        raise ValueError("Wrong first-day prefix")
    if obs["target_hours"] != lock["hours"]:
        raise ValueError("Landmarks differ")
    fields = {k: prefix["fields"][k] for k in lock["fields"] if k in obs["fields"]}
    raw = {k: np.array(obs["fields"][k]["observed"], dtype=float) for k in fields}
    # A zero target is valid. The count scale is the primary reference for
    # that case, with a half-count supplied to both terms of any log ratio.
    available = {k: f for k, f in fields.items() if np.isfinite(raw[k]).all() and np.min(raw[k]) >= 0}
    records, summaries = {}, defaultdict(lambda: defaultdict(list))
    for name, f in available.items():
        x = first_day(f)
        p = {key: np.asarray(v) for key, v in lock["fields"][name]["predictions"].items()}
        p["persistence"] = np.repeat(x[-1], len(lock["hours"]))
        adaptive = {}
        for tier in ("same_condition", "cross_condition"):
            training = donors(name, available, tier)
            adaptive[tier] = training
            if not training:
                continue
            z = np.stack([first_day(available[k]) for k in training])
            y = np.stack([raw[k] for k in training])
            offset = .5*(y==0)
            log_growth = np.log2((y+offset)/(z[:, -1, None]+offset))
            p.update({tier+"_"+method: vals for method, vals in empirical_forecasts(x,z,log_growth).items()})
        result = {}
        for key, estimate in p.items():
            actual = raw[name]
            offset = .5*(actual==0)
            loss = np.abs(np.log2((estimate+offset)/(actual+offset)))
            count_error = np.abs(actual-estimate)
            result[key] = {"forecasts": estimate.tolist(), "absolute_log_error": loss.tolist(),
                           "absolute_count_error": count_error.tolist()}
            summaries[str(f["magnification"])][key].append((f["group_id"],loss,count_error))
        records[name] = {"magnification": f["magnification"], "group_id": f["group_id"], "training": adaptive,
                         "observed": raw[name].tolist(), "outputs": result}
    reports = {}
    for group, methods in summaries.items():
        reports[group] = {}
        for key, rows in methods.items():
            blocks = sorted({r[0] for r in rows})
            field = np.stack([r[1] for r in rows])
            well = np.stack([np.mean([r[1] for r in rows if r[0]==b],axis=0) for b in blocks])
            counts = np.stack([r[2] for r in rows])
            reports[group][key] = {"fields": len(rows), "groups": len(blocks), "field_log_mae": field.mean(axis=0).tolist(),
                                   "median_field_log_error": np.median(field, axis=0).tolist(),
                                   "group_log_mae": well.mean(axis=0).tolist(), "mean_count_error": counts.mean(axis=0).tolist()}
    return {"hours": lock["hours"], "freeze_sha256": expected, "outcomes_sha256": fingerprint(observations),
            "excluded_prefixes": lock["excluded_prefixes"], "results": reports, "fields": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prefix", "observations", "frozen", "output"):
        parser.add_argument(field,type=Path)
    parser.add_argument("--expected",required=True)
    args = parser.parse_args()
    save(args.output,score(args.prefix,args.observations,args.frozen,args.expected))
    print(fingerprint(args.output))
