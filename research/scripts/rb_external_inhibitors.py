"""Predict drug arrest and release with a measured two-state model and locked kinetic trajectories."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from rb_external_min import fields, sha, summarize

ARMS = (("CDK46i","CDK46iRelease"),("Meki","MekiRelease"))


def states(high, low, returned, times, retained):
    if not 0 < low < returned < high <= 100 or not 0 <= retained <= 1:
        raise ValueError("Two-state calibration requires ordered fractions and bounded residual activity")
    times = np.array(times,dtype=float)
    if not np.isfinite(times).all() or np.any(times<0):
        raise ValueError("Expected nonnegative hours")
    off = np.log(high/low)/48.
    on = -np.log((high-returned)/(high-low))/24.
    floor = retained*high
    arrested = floor+(high-floor)*np.exp(-off*times)
    low_48 = floor+(high-floor)*np.exp(-off*48.)
    recovered = high+(low_48-high)*np.exp(-on*24.)
    return arrested,float(recovered)


def bounded_shift(target, reference, measured):
    def odds(p):
        return logit(np.clip(np.asarray(p)/100.,1.e-8,1.-1.e-8))
    return 100.*expit(odds(measured) + odds(target) - odds(reference))


def freeze(folder):
    matched = json.loads((folder/"rb_external_min_scores.json").read_text())
    primary = json.loads((folder/"rb_external_min_frozen.json").read_text())
    turnover = json.loads((folder/"rb_external_turnover.json").read_text())
    arms = ["CDK46i","MEKi"]
    original = np.array(primary["predicted_percent"]["none_S807_811_lognormal"])
    changed = np.array(turnover["Min"]["measured"]["none_S807_811_lognormal"]["predicted_percent"])
    basals = {"original":original,"measured":changed}
    all_scores, source_sha = {}, {}
    for threshold,panel in matched["outcomes"].items():
        high, low, recovered = [panel["conditions"][s]["mean_well_percent"] for s in ("control","withdrawal","release")]
        groups = {}
        for drug in arms:
            methods = {"full_control_persistence":[high,high], "ideal_arrest_return":[0.,high],
                       "previous_Min_withdrawal_release":[low,recovered],
                       "donor_48h_ligand_transfer":primary["predicted_percent"]["donor_48h_low_transfer"][1:]}
            for variant in ("original","measured"):
                path = folder/f"rb_phase_drug_{variant}_{drug}.json.gz"
                native = json.loads(gzip.decompress(path.read_bytes()))
                source_sha[path.name] = sha(path)
                for potency, projections in native["predictions_at_48_and_72"].items():
                    absolute = np.array(projections["absolute"])
                    label = variant+"_"+potency
                    methods[label+"_absolute"] = absolute.tolist()
                    methods[label+"_control_anchored"] = (absolute - basals[variant][0] + high).tolist()
                    methods[label+"_analog_delta"] = (absolute - basals[variant][1:] + [low,recovered]).tolist()
                    methods[label+"_analog_logodds"] = bounded_shift(absolute,basals[variant][1:],[low,recovered]).tolist()
                    # Agent's assay-specific native link calibrated on measured Min serum states.
                    if threshold == "otsu":
                        methods[label+"_serum_curve"] = projections["serum_calibrated"]
                if variant == "original":
                    rate = native["retained_activity"]
                    for potency, residual in rate.items():
                        on, wash = states(high, low, recovered, [48], residual)
                        methods["two_state_"+potency+"_residual"] = [on[0],wash]
            on, wash = states(high,low,recovered,[48],0.)
            methods["two_state_full_blockade"] = [on[0],wash]
            groups[drug] = methods
        all_scores[threshold] = {"cutoff":panel["cutoff_log2"],"predictions":groups}
    return {"source_sha256":source_sha, "condition_order":["drug_48h","washout_24h"],
            "prediction_panels":all_scores,"plan_sha256":sha(folder.parent/"docs/RB_EXTERNAL_INHIBITOR_PLAN.md")}


def score(raw, forecast, expected):
    if sha(forecast) != expected:
        raise ValueError("Forecast changed")
    frozen = json.loads(forecast.read_text())
    wells, files = {}, {}
    for pair in ARMS:
        for name in pair:
            wells[name],files[name] = fields(raw/name)
    rankings = {}
    for threshold,panel in frozen["prediction_panels"].items():
        obs = {k:summarize(w,panel["cutoff"]) for k,w in wells.items()}
        scores = {}
        for drug, pair in zip(("CDK46i","MEKi"),ARMS):
            actual = np.array([obs[k]["mean_well_percent"] for k in pair])
            for k,pred in panel["predictions"][drug].items():
                scores.setdefault(k,{})[drug] = float(np.mean(abs(actual - pred)))
        rankings[threshold] = {"observations":obs,"scores":{k:{"per_drug_MAE_pp":v,
             "equal_4_condition_MAE_pp":float(np.mean(list(v.values()))) if len(v)==2 else None} for k,v in scores.items()}}
    return {"frozen_sha256":expected,"panels":rankings,"raw_field_sha256":files}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","score"))
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--forecast",type=Path)
    cli.add_argument("--sha256")
    args = cli.parse_args()
    if args.mode == "score" and not(args.forecast and args.sha256):
        cli.error("Supply forecast and sha256")
    out = freeze(args.folder) if args.mode == "freeze" else score(args.folder,args.forecast,args.sha256)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
