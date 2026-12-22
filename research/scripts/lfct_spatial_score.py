"""Score frozen Clemson third-day forecasts without using the receiving target to fit any model."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from lfct_spatial_model import METHODS, ORIGIN, digest, event_rates, read_fields, records
from lineage_clock import load, save


def auc(positive, scores):
    npos = int(sum(positive))
    nneg = len(positive)-npos
    if not npos or not nneg:
        return None
    ranks = rankdata(scores)
    return float((ranks[positive].sum()-npos*(npos+1)/2)/(npos*nneg))


def score_events(sample, model, first_transition):
    keep = sample["events"][:,0] >= first_transition
    _, zone, born, age, kind = sample["events"][keep].T
    terminal = kind != 0
    ending = kind[terminal] == 2
    metrics = {name: {} for name in ("terminal_auc","terminal_logloss","all_logloss","ending_auc","division_auc")}
    metrics["by_zone"] = [[int(np.sum((zone==z)&(kind==event))) for event in (0,1,2)] for z in (0,1)]
    metrics["terminal_auc"]["edge_distance"] = auc(ending, -sample["distance"][keep][terminal])
    for method in METHODS:
        div, end = event_rates(model, method, zone, born, age)
        probs = np.array([1-div-end, div, end]).T
        metrics["all_logloss"][method] = float(-np.mean(np.log(probs[np.arange(len(kind)),kind])))
        p = (end/(div+end))[terminal]
        metrics["terminal_auc"][method] = auc(ending, p)
        metrics["terminal_logloss"][method] = float(-np.mean(np.log(np.where(ending,p,1-p)))) if len(p) else None
        metrics["ending_auc"][method] = auc(kind==2, end)
        metrics["division_auc"][method] = auc(kind==1, div)
    return metrics


def score(raw, results, frozen, expected):
    if digest(frozen) != expected:
        raise ValueError("Frozen file differs from its registered checksum")
    locked = load(frozen)
    if digest(Path(__file__).with_name("lfct_spatial_model.py")) != locked["model_sha256"]:
        raise ValueError("Event hazards differ from the frozen model code")
    targets = np.asarray(locked["target_frames"])
    views = read_fields(raw, results, int(max(targets)))
    counts = {field: np.asarray(view["counts"])[targets] for field,view in views.items()}
    fields = {}
    for name, row in locked["fields"].items():
        view = views[name]
        anchor = int(view["counts"][ORIGIN])
        if anchor != row["count48"] or name in row["donor_fields"]:
            raise ValueError("Receiving origin or donor membership differs")
        predicted = dict(row["counts"])
        ratios = [np.maximum(.5, counts[d]) / views[d]["counts"][ORIGIN] for d in row["donor_fields"]]
        predicted["donor_third_day"] = (anchor*np.exp(np.median(np.log(ratios),axis=0))).tolist()
        observed = counts[name]
        errors, logerrors = {}, {}
        for method, trajectory in predicted.items():
            errors[method] = abs(trajectory-observed).tolist()
            logerrors[method] = abs(np.log2(np.maximum(.5,trajectory)/np.maximum(.5,observed))).tolist()
        fields[name] = {"observed_counts": observed.tolist(),"predictions": predicted,
                        "absolute_errors": errors, "absolute_log2_errors": logerrors,
                        "events": score_events(records(view), row["model"], ORIGIN + int(name=="FLD_102"))}
    by_count = {}
    for method in next(iter(fields.values()))["predictions"]:
        errs = np.array([row["absolute_errors"][method] for row in fields.values()])
        logs = np.array([row["absolute_log2_errors"][method] for row in fields.values()])
        by_count[method] = {"endpoint_nuclei": float(errs[:,-1].mean()), "endpoint_log2": float(logs[:,-1].mean()),
                            "all_nuclei": float(errs.mean()), "all_log2": float(logs.mean())}
    by_event = {}
    for metric in ("terminal_auc","terminal_logloss","all_logloss","ending_auc","division_auc"):
        by_event[metric] = {}
        for method in next(iter(fields.values()))["events"][metric]:
            each = [r["events"][metric][method] for r in fields.values() if r["events"][metric][method] is not None]
            by_event[metric][method] = {"mean": float(np.mean(each)) if each else None, "wells": len(each)}
    return {"prediction_sha256": expected,"fields": fields,"count_performance": by_count,"event_performance": by_event}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","results","frozen","output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    save(args.output, score(args.raw,args.results,args.frozen,args.sha256))
    print(digest(args.output))
