"""Score sealed HMS forecasts at their actual targets, with leave-one-recording-out growth controls."""
import argparse
from pathlib import Path

import numpy as np

from hms_vehicle_growth_data import digest
from lineage_clock import load, save


def held_donors(anchors, measured, aligned):
    output = {}
    for target, anchor in anchors.items():
        folds = []
        for donor, row in measured.items():
            if donor == target:
                continue
            source = row["log_interpolated_counts_at_anchor"][target] if aligned else anchors[donor]
            folds.append(np.asarray(row["observed"]) / source)
        output[target] = anchor * np.exp(np.median(np.log(folds), axis=0))
    return output


def score(prefix, observed, sources):
    truth = load(observed)
    expected = digest(prefix)
    if truth["prefix_sha256"] != expected:
        raise ValueError("Outcomes have wrong prefix")
    views = load(prefix)["recordings"]
    anchors = {r:v["counts"][-1] for r,v in views.items()}
    targets = truth["target_hours"]
    predictions = {}
    hashes = {}
    for spec in sources:
        sha, name = spec.split("=",1)
        path = Path(name)
        if digest(path) != sha:
            raise ValueError("Forecast checksum mismatch")
        declared = load(path)
        inputs = declared.get("input_sha256", declared.get("sources", {}))
        if inputs.get(prefix.name) != expected:
            raise ValueError("Forecast has wrong prefix")
        clocks = declared.get("target_hours", [declared.get("target_hour")])
        cols = [targets.index(h) for h in clocks]
        subset = bool("target_hour" in declared)
        for r, row in declared["recordings"].items():
            for key, curve in row["predictions"].items():
                method = "density_" + key if subset else key
                pred = predictions.setdefault(method,{"clocks":clocks,"indices":cols,"recordings":{}})
                pred["recordings"][r] = np.atleast_1d(curve)
        hashes[path.name] = sha
    for name, align in (("HMS_other_two_own_origins",False), ("HMS_other_two_held_origin",True)):
        estimates = held_donors(anchors,truth["recordings"],align)
        predictions[name] = {"clocks":targets,"indices":list(range(len(targets))),"recordings":estimates}
    report = {}
    for method, row in predictions.items():
        p = np.stack([row["recordings"][r] for r in sorted(views)])
        y = np.stack([np.array(truth["recordings"][r]["observed"])[row["indices"]] for r in sorted(views)])
        if p.shape != y.shape or (p<=0).any() or not np.isfinite(p).all():
            raise ValueError("Invalid prediction shape or scale")
        absolute, log_error = abs(p-y), abs(np.log2(p/y))
        report[method] = {"clock":row["clocks"], "predictions":p.tolist(), "absolute_error":absolute.tolist(),
                          "absolute_log2_error":log_error.tolist(), "mean_log2_error":float(log_error.mean()),
                          "endpoint_log2_mae":float(log_error[:,-1].mean()), "endpoint_count_mae":float(absolute[:,-1].mean())}
    return {"input_sha256":expected, "outcomes_sha256":digest(observed), "forecast_hashes":hashes,
            "records":sorted(views), "methods":report}


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("prefix","observed","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("sealed_inputs",nargs="+")
    args=cli.parse_args()
    save(args.output,score(args.prefix,args.observed,args.sealed_inputs))
    print(digest(args.output))
