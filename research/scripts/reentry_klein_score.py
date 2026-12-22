"""Evaluate temporal shape of restored RB phosphorylation against two bulk blots."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from rb_phase_min_drug import read_gz


PRIMARY_SHA="1dfca6587c0c82ede97c9d66c241ea2bb4132e22cea8ab2453894024275c1014"
FIGURE_SHA="df3e3a5e107594eda5442db6b0bb48deb7d9474fee47b101d75205de09b1e614"
HOURS=[0,1,3,6,9,12,15,18,21,24]


def intensity(gray,centers,halfwidth,band,flanks,mode):
    output=[]
    for x in centers:
        stripe=gray[:,x-halfwidth:x+halfwidth+1]
        sample=stripe[band[0]:band[1]].astype(float)
        local=np.median(np.row_stack([stripe[lo:hi] for lo,hi in flanks]),axis=0)
        signal=(local-sample) if mode=="darkness" else np.log((local+.5)/(sample+.5))
        output.append(float(signal.sum()))
    return np.array(output)


def evaluate(figure,results):
    model_file=results/"reentry_recruitment_frozen.json.gz"
    if sha256(figure.read_bytes()).hexdigest()!=FIGURE_SHA or sha256(model_file.read_bytes()).hexdigest()!=PRIMARY_SHA:
        raise ValueError("Unexpected source image or forecasts")
    model=read_gz(model_file)
    source=read_gz(results/"rb_phase_min_frozen.json.gz")
    start=source["hours"].index(48)
    raw=source["curves"]["release"]
    trajectories={k.split("/")[1]:v for k,v in model["pRB"].items() if k.startswith("conventional/")}
    trajectories["old_prevalence"]=model["unmonotonized_original"]["conventional"]
    trajectories["native_pRBpp_concentration"]=raw["pRBpp"][start:]
    t=np.asarray(model["hours"])
    normalized={}
    for name,v in trajectories.items():
        vals=np.interp(HOURS,t[:len(v)],v)
        normalized[name]=(vals-vals[0])/(vals[-1]-vals[0])
    # No internal time point is used to set the measurement scale.
    normalized.update({"linear_endpoints":np.array(HOURS)/24.,"hold_initial":np.zeros(len(HOURS)),
                       "midpoint":np.full(len(HOURS),.5)})
    gray=np.asarray(Image.open(figure).convert("L"))
    centers=np.rint(np.linspace(22,282,10)).astype(int)
    ledgers={}
    for half in (6,9,12):
        for method in ("darkness","optical_density"):
            def strength(band,flanks):
                return intensity(gray,centers,half,band,flanks,method)
            total=strength((580,594),[(570,577),(596,601)])
            if np.any(total<=0):
                raise ValueError("Background subtraction removes total RB")
            for site,band,flanks in [("S807_811",(658,676),[(648,655),(678,685)]),
                                     ("S780",(624,634),[(614,622),(635,641)])]:
                site_amount=strength(band,flanks)
                ratio=site_amount/total
                target=(ratio-ratio[0])/(ratio[-1]-ratio[0])
                ledgers[f"{site}/{half}/{method}"]={"hours":HOURS,"total_RB":total.tolist(),
                    "site_signal":site_amount.tolist(),"site_over_total":ratio.tolist(),
                    "endpoint_scaled":target.tolist(),"endpoint_span_over_peak_to_peak":float(abs(ratio[-1]-ratio[0])/np.ptp(ratio)),
                    "mae_internal":{k:float(np.mean(abs(target[1:-1]-v[1:-1]))) for k,v in normalized.items()},
                    "spearman":{k:float(spearmanr(ratio,v).statistic) for k,v in normalized.items() if np.ptp(v)>0}}
    return {"site_timing_unit":"0h-to-24h bulk site/total change; internal clocks only",
            "primary":"S807_811/9/darkness","source_sha256":FIGURE_SHA,"forecast_sha256":PRIMARY_SHA,
            "predicted":{k:v.tolist() for k,v in normalized.items()},"extractions":ledgers}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("figure","results","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.figure,a.results),sort_keys=True,allow_nan=False,indent=2)+"\n")
