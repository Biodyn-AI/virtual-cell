"""Transfer late MEK-inhibitor arrest from independent full/withdrawal and matched-drug measurements."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from rb_external_inhibitors import states
from rb_external_min import sha

TIMES = np.array([0,24,48,72])


def freeze(folder, include_residual=False):
    min_cycle = json.loads((folder/"rb_external_min_scores.json").read_text())
    min_drug = json.loads((folder/"rb_external_inhibitors_scores.json").read_text())
    methods, sources = {}, {}
    for threshold in ("otsu","mixture"):
        serum = min_cycle["outcomes"][threshold]["conditions"]
        drug = min_drug["panels"][threshold]["observations"]
        high = serum["control"]["mean_well_percent"]
        low = serum["withdrawal"]["mean_well_percent"]
        returned = serum["release"]["mean_well_percent"]
        pd48 = drug["Meki"]["mean_well_percent"]
        pd_return = drug["MekiRelease"]["mean_well_percent"]
        serum_dynamic,_ = states(high, low, returned, TIMES, 0.)
        pd_dynamic,_ = states(high, pd48, pd_return, TIMES, 0.)
        models = {"serum_states":serum_dynamic, "matched_drug_states":pd_dynamic,
                  "matched_drug_states_plateau":np.maximum(pd_dynamic,pd48),
                  "matched_drug_48h_persistence":[high,pd48,pd48,pd48],
                  "matched_drug_linear":np.clip(high+(pd48-high)*TIMES/48,0,100),
                  "serum_48h_persistence":[high,low,low,low], "ideal_arrest":[high,0,0,0],
                  "full_control_persistence":np.repeat(high,4)}
        if include_residual:
            p = folder / "rb_phase_drug_original_MEKi.json.gz"
            retained = json.loads(gzip.decompress(p.read_bytes()))["retained_activity"]
            sources[p.name] = sha(p)
            for name, residual in retained.items():
                models["serum_states_" + name + "_residual"], _ = states(
                    high, low, returned, TIMES, residual
                )
        for variant in ("original","measured"):
            p=folder/f"rb_phase_miller_{variant}.json.gz"
            r=json.loads(gzip.decompress(p.read_bytes()))
            sources[p.name]=sha(p)
            for dose, pred in r["predictions"].items():
                if dose=="control":
                    continue
                name=variant+"_"+dose
                models[name+"_absolute"]=pred["absolute"]
                models[name+"_Min_serum_calibrated"]=pred["Min_serum_calibrated"]
                if dose=="primary":
                    profiles={"conc":np.array(pred["molecular_nM"]),"log_conc":np.log(pred["molecular_nM"])}
                    for k,curve in profiles.items():
                        fraction=(curve-curve[0])/(curve[2]-curve[0])
                        models[name+"_drug_"+k]=high+(pd48-high)*fraction
        methods[threshold]={k:np.array(v).tolist() for k,v in models.items()}
    return {"clocks_h":TIMES.tolist(),"forecast_percent":methods,"native_sha256":sources,
            "plan_sha256":sha(folder.parent/"docs/RB_EXTERNAL_MILLER_PLAN.md")}


def summarize(controls, forecast):
    curves = {}
    for name, values in forecast.items():
        v = np.asarray(values)
        candidates={"absolute":v, "baseline_difference":v+controls[0]-v[0],
                    "baseline_ratio":v*controls[0]/v[0] if v[0]>0 else None}
        curves[name]={}
        for method,p in candidates.items():
            if p is not None:
                curves[name][method]={"MAE_pp":float(np.mean(abs(controls[1:]-p[1:]))),
                                      "predicted":p.tolist()}
    return curves


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--include-residual",action="store_true")
    a=cli.parse_args()
    a.output.write_text(json.dumps(freeze(a.folder,a.include_residual),indent=2,allow_nan=False)+"\n")
