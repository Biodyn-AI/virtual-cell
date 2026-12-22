"""Freeze counts for a new well using already evaluated donor wells from the same experiment."""
import argparse
from pathlib import Path
import numpy as np
from field_growth_forecast import empirical_forecasts, external_forecasts, first_day
from fucci_division_forecast import fingerprint
from lineage_clock import load, save


def freeze(candidate, donor_prefix, donor_targets, external_model):
    target, donor, observed = map(load, (candidate,donor_prefix,donor_targets))
    if observed["prefix_sha256"] != fingerprint(donor_prefix):
        raise ValueError("Donor labels and first-day profiles are from different studies")
    if target["target_hours"] != observed["target_hours"]:
        raise ValueError("Target horizons differ from the six-well training set")
    fitted = load(external_model)
    panels = {}
    for name, field in target["fields"].items():
        chosen = [k for k, f in donor["fields"].items() if k in observed["fields"] and f["group_id"]!=field["group_id"]
                  and f["magnification"]==field["magnification"]]
        if len(chosen) != 6 or name in chosen:
            raise ValueError("The held well must be separate from the six enrolled donor wells")
        x = np.stack([first_day(donor["fields"][d]) for d in chosen])
        y = np.stack([observed["fields"][d]["observed"] for d in chosen])
        if np.min(y) <= 0:
            raise ValueError("The registered pooled-donor reference contained an empty target")
        before = first_day(field)
        p = empirical_forecasts(before,x,np.log2(y/x[:,-1,None]))
        p.update({"gompertz_"+k:v for k,v in external_forecasts(before,target["target_hours"],fitted["attenuation"]).items()})
        p["persistence"] = np.repeat(before[-1],len(target["target_hours"]))
        panels[name] = {"training_wells": chosen, "predictions": {"held_"+k:v.tolist() for k,v in p.items()}}
    return {"prefix_sha256": fingerprint(candidate),"target_hours":target["target_hours"],"fields":panels,
            "sources": {p.name:fingerprint(p) for p in (donor_prefix,donor_targets,external_model)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate","donor_prefix","donor_targets","external_model","output"):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    save(a.output,freeze(a.candidate,a.donor_prefix,a.donor_targets,a.external_model))
    print(fingerprint(a.output))
