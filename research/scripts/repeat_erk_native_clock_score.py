"""Score native 45-minute forecasts after a verified dual-site numerical issuance."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from repeat_erk_native_clock import bern, baltimore, paired_truth
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

NOMINEE = "standardized/calibrated_field_adaptation"


def compare_blocks(loss, groups, names, candidate, samples=4000):
    idx=names.index(candidate)
    contenders=np.arange(len(names))!=idx
    avg=loss.mean(0)
    best=avg[contenders].min()
    keys,number=np.unique(groups,return_inverse=True)
    members=[np.flatnonzero(number==k) for k in range(len(keys))]
    rng=np.random.default_rng(640092)
    # A sampled condition contributes all its original fields, including repeats.
    rows=np.empty((samples,len(names)))
    for i,draw in enumerate(rng.integers(len(keys),size=(samples,len(keys)))):
        rows[i]=loss[np.concatenate([members[j] for j in draw])].mean(0)
    paired=rows-rows[:,idx,None]
    return {"method_mae":dict(zip(names,avg.tolist(),strict=True)),
            "strongest":[n for j,n in enumerate(names) if contenders[j] and abs(avg[j]-best)<=1e-12],
            "rank":1+int((avg<avg[idx]-1e-12).sum()), "gain":float(best-avg[idx]),
            "resampled_best_95":np.quantile(paired[:,contenders].min(1),[.025,.975]).tolist(),
            "compared_to_nominee_95":dict(zip(names,np.quantile(paired,[.025,.975],axis=0).T.tolist(),strict=True)),
            "blocks":len(keys),"draws":samples}


def review(root, restored):
    stage=root/"clocked"
    registration=json.loads((stage/"masked.json").read_text())
    issued=json.loads((stage/"predictions.json").read_text())
    if (digest(restored/"clocked/predictions.npz")!=issued["sha256"]
        or digest(stage/"predictions.npz")!=issued["sha256"] or issued["methods"]!=39
        or digest(stage/"registered_plan.md")!=registration["protocol"]
        or digest(stage/"tracking.npz")!=registration["tracking"]
        or digest(stage/"masked.npz")!=registration["packet"] or registration["packet"]!=issued["packet_sha256"]):
        raise ValueError("Both original receiving issues must be complete and physically restored")
    with (np.load(stage/"tracking.npz") as tr,np.load(stage/"predictions.npz") as bank,
          np.load(stage/"masked.npz") as source):
        ids,fields,tracks=tr["ids"],tr["fields"],tr["tracks"]
        if not np.array_equal(ids,bank["labels"]) or not np.array_equal(ids,source["ids"]):
            raise ValueError("Issuance or tracking sequence differs")
        names=bank["names"].tolist()
        values,iqr=bank["values"],source["query_x"][:,4]
        truth=np.full(len(ids),np.nan)
        status=np.full(len(ids),"",dtype="U12")
    all_fields,groups=baltimore(root,(45,90))
    extra,other=bern(root,(45,90))
    all_fields.update(extra)
    groups.update(other)
    if set(all_fields)!=set(registration["fields"]):
        raise ValueError("Measured optical field roster differs")
    report={"nominee":NOMINEE,"issue_sha256":issued["sha256"],"fields":{},"studies":{}}
    field_errors={}
    for field,times in sorted(all_fields.items()):
        keys=sorted(times[45])
        rows=np.flatnonzero(fields==field)
        if (len(rows)!=len(keys) or [field+"/"+k for k in keys]!=ids[rows].tolist()
            or [times[45][k][0] for k in keys]!=tracks[rows].tolist()
            or not np.all(iqr[rows]==iqr[rows[0]]) or registration["fields"][field]["condition"]!=groups[field]):
            raise ValueError("Study or physical source identities differ at release")
        outcome,reasons=paired_truth(times[45],times[90])
        truth[rows]=[outcome[k] for k in keys]
        status[rows]=[reasons[k] for k in keys]
        obs=rows[np.isfinite(truth[rows])]
        if not len(obs):
            raise ValueError("No observed outcomes in a registered field")
        mae=np.mean(np.abs(values[obs]-truth[obs,None]),axis=0)
        field_errors[field]=mae,iqr[rows[0]]
        candidate=names.index(NOMINEE)
        best=np.delete(mae,candidate).min()
        report["fields"][field]={"enrolled":len(rows),"observed":len(obs),"condition":groups[field],
            "link_status":dict(Counter(status[rows])),"issue_iqr":float(iqr[rows[0]]),
            "native_mae":dict(zip(names,mae.tolist(),strict=True)),"gain":float(best-mae[candidate])}
    for site,stratum in (("Bern","DMSO+DMSO"),("Baltimore","EGF10ng")):
        included=[f for f in field_errors if f.startswith(site+"/")]
        info={}
        for units in ("native","field_iqr"):
            use=[f for f in included if units=="native" or field_errors[f][1]>0]
            loss=np.array([field_errors[f][0] / (field_errors[f][1] if units=="field_iqr" else 1.) for f in use])
            primary=compare_blocks(loss,use,names,NOMINEE)
            clustered=compare_blocks(loss,[groups[f] for f in use],names,NOMINEE)
            subset=np.array([groups[f]==stratum for f in use])
            info[units]={"fields":primary,"conditions":clustered,
                "specified_stratum":{"condition":stratum,"fields":int(subset.sum()),
                  "method_mae":dict(zip(names,loss[subset].mean(0).tolist(),strict=True))}}
        report["studies"][site]=info
    measured=stage/"held_observations.npz"
    save_npz(measured,dict(ids=ids,observed_log2_erk_ratio=truth,link_status=status))
    report["observations_sha256"]=digest(measured)
    save_json(stage/"held_scores.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("restored",type=Path)
    args=cli.parse_args()
    review(args.root,args.restored)
