"""Score the checksum-verified joint issue after recovery of the held Harvard forecast bank."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from repeat_erk_poststim_harvard import linked_endpoint, read_source
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def compare(truth, fields, forecasts, names, scale, status):
    candidate = names.index("standardized/calibrated_field_adaptation")
    rivals = np.arange(len(names)) != candidate
    report = {"fields": {}, "uncertainty_unit": "cells within fixed fields from one acquisition"}
    groups = []
    for field in sorted(set(fields)):
        rows = fields == field
        measured = rows & np.isfinite(truth)
        errors = np.abs(forecasts[measured] - truth[measured,None])
        if not len(errors):
            raise ValueError(f"No observable endpoints for {field}")
        if len(set(scale[rows])) != 1:
            raise ValueError("Field standardization changed across its cells")
        spread = float(scale[rows][0])
        groups.append((errors, spread))
        report["fields"][field] = {
            "enrolled": int(rows.sum()), "observable": len(errors),
            "link_status": {k:int(v) for k,v in Counter(status[rows]).items()},
            "issue_field_iqr": spread, "native_mae": dict(zip(names, errors.mean(0).tolist(), strict=True)),
        }
    for normalized, label in ((False, "native"),(True, "field_iqr")):
        values = [loss / spread if normalized else loss for loss, spread in groups if not normalized or spread>0]
        if not values:
            report[label] = None
            continue
        scores = np.mean([loss.mean(0) for loss in values], axis=0)
        winner = np.flatnonzero(rivals)[np.argmin(scores[rivals])]
        rng = np.random.default_rng(640091)
        margins = []
        for _ in range(2000):
            boot = np.mean([loss[rng.integers(len(loss),size=len(loss))].mean(0) for loss in values],axis=0)
            margins.append(boot[rivals].min()-boot[candidate])
        report[label] = {"fields_scored":len(values),"method_mae": dict(zip(names,scores.tolist(),strict=True)),
                         "rank":1+int(np.sum(scores<scores[candidate]-1e-12)), "strongest":names[winner],
                         "gain": float(scores[winner]-scores[candidate]),
                         "paired_gain_95": np.quantile(margins,[.025,.975]).tolist()}
    return report


def review(root, restored):
    stage = root/"poststim"
    folder = root/"metadata/harvard_dualsensor"
    issue = json.loads((stage/"harvard_predictions.json").read_text())
    registered = json.loads((stage/"harvard_masked.json").read_text())
    # Require the physically restored copy to match this bank before target access.
    if (digest(restored/"poststim/harvard_predictions.npz") != issue["sha256"]
        or digest(stage/"harvard_predictions.npz") != issue["sha256"] or issue["methods"] != 39
        or digest(stage/"repeat_erk_poststim_cross_assay_plan.md") != registered["protocol"]
        or digest(stage/"harvard_issue_tracking.npz") != registered["tracks"]
        or digest(stage/"harvard_masked.npz") != issue["packet_sha256"]
        or issue["packet_sha256"] != registered["packet"]):
        raise ValueError("Held bank or restoration failed verification")
    with (np.load(stage/"harvard_predictions.npz") as bank,
          np.load(stage/"harvard_issue_tracking.npz") as tracked,
          np.load(stage/"harvard_masked.npz") as packet):
        ids, fields = tracked["ids"], tracked["fields"]
        if not np.array_equal(bank["labels"],ids) or not np.array_equal(packet["ids"],ids):
            raise ValueError("Forecast and tracked object IDs differ")
        forecasts, names, iqr = bank["values"], bank["names"].tolist(), packet["query_x"][:,4]
        truth = np.full(len(ids),np.nan)
        status = np.empty(len(ids),dtype="U12")
        coverage = {}
        for field in sorted(set(fields)):
            frames, minutes, indices, sha = read_source(folder,field,include_endpoint=True)
            original = registered["fields"][field]
            if minutes!=original["native_minutes"] or indices!=original["zero_based_indices"] or sha!=original["sha256"]:
                raise ValueError("Original Harvard stimulus clock changed")
            future, conflicts = frames[-1]
            physical = frames[-2][0]
            keylist = [field+"/"+float(x).hex()+"/"+float(y).hex() for x,y in physical]
            ix = np.flatnonzero(fields==field)
            if not np.array_equal(ids[ix],keylist):
                raise ValueError("Minute-45 physical roster changed")
            coverage[field] = {"measured_distinct_positions":len(future),"conflicting_positions":conflicts}
            for row, (_, traces) in zip(ix, physical.values(),strict=True):
                if tracked["trace_ids"][row] != ",".join(map(str,traces)):
                    raise ValueError("Issue-time original tracking membership changed")
                value, reason = linked_endpoint(traces, future)
                truth[row] = np.log2(value) if reason=="unique" else np.nan
                status[row] = reason
    p=stage/"harvard_held_observations.npz"
    save_npz(p,{"ids":ids,"observed_log2_erk_fret":truth,"link_status":status})
    save_json(stage/"harvard_held_scores.json",dict(issue_sha256=digest(stage/"harvard_predictions.json"),
              held_observations_sha256=digest(p), physical_endpoint=coverage, scores=compare(truth,fields,forecasts,names,iqr,status)))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("restored",type=Path)
    a=cli.parse_args()
    review(a.root,a.restored)
