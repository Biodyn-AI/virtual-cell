"""Rescore sealed Rakshit forecasts against independently checked printed mean curves."""
import argparse
import json
from pathlib import Path

import numpy as np

from fate_arrest_external import error_range
from fate_transfer_cdk2 import digest
from lineage_clock import load, save


def review(folder, readings, pdf):
    annotation=json.loads(readings.read_text())
    frozen=folder/"fate_arrest_external_frozen.json.gz"
    if digest(pdf)!=annotation["pdf_sha256"] or digest(frozen)!=annotation["frozen_sha256"]:
        raise ValueError("Unexpected manuscript or frozen forecasts")
    forecasts=load(frozen)["forecasts"]
    early=load(folder/"fate_arrest_external_prefix.json.gz")
    outcomes={}
    for key,truth in annotation["observed"].items():
        if truth is None:
            outcomes[key]={"measured":False}
            if key in annotation["bounded_only"]:
                low,high = annotation["bounded_only"][key]
                # Endpoints alone determine the absolute-error bounds; no
                # central estimate of the visually occluded mean is needed.
                outcomes[key]["graphical_bounds"]=[low,high]
                outcomes[key]["model_error_bounds"]={
                    name:error_range(values,[low,low,high]) for name,values in forecasts[key].items()}
            continue
        if len(truth)!=3 or not 0<truth[0]<=truth[1]<=truth[2]:
            raise ValueError("Unordered audit bounds")
        group,condition,hour=key.split("/")
        guesses=dict(forecasts[key])
        other={"scramble":"MTF1_KD","MTF1_KD":"scramble"}.get(group)
        opposite=annotation["observed"].get(f"{other}/{condition}/{hour}")
        if opposite:
            anchor=np.array(early[f"{group}/{condition}/12"]["range"])
            other_anchor=np.array(early[f"{other}/{condition}/12"]["range"])
            guesses["observed_other_genotype"]=(anchor*np.asarray(opposite)/other_anchor[::-1]).tolist()
        models={}
        for name,values in guesses.items():
            signed=float(np.log2(values[1]/truth[1]))
            models[name]={"signed_log2":signed,"mae":abs(signed),"uncertainty":error_range(values,truth),
                          "predicted":values}
        outcomes[key]={"measured":True,"observed":truth,"models":models}
    pooled={}
    for group in ("scramble","MTF1_KD","reporters_pooled"):
        for hour in (24,35,48):
            for deficient in ("ZD2","ZD3"):
                paired=[outcomes.get(f"{group}/{arm}/{hour}",{}) for arm in ("MM",deficient)]
                if not all(p.get("measured") for p in paired):
                    continue
                common=set(paired[0]["models"]).intersection(paired[1]["models"])
                combined={}
                for name in sorted(common):
                    measurements=[p["models"][name] for p in paired]
                    combined[name]={"mae":float(np.mean([m["mae"] for m in measurements])),
                                    "uncertainty":np.mean([m["uncertainty"] for m in measurements],axis=0).tolist()}
                pooled[f"{group}/MM+{deficient}/{hour}"]=combined
    return {"previous_automatic_scores_sha256":digest(folder/"fate_arrest_external_scores.json.gz"),
            "frozen_sha256":digest(frozen), "audited_observations_sha256":digest(readings),
            "pdf_sha256":digest(pdf), "outcomes":outcomes, "paired_scores":pooled}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","readings","pdf","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    save(args.output,review(args.folder,args.readings,args.pdf))
    print(digest(args.output))
