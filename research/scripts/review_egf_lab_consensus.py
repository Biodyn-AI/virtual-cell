"""Transfer the portion of early EGF RNA changes shared by independent donor laboratories."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from fit_early_lab_egf import assemble, donor_points, fit, kernel
from forecast_osm_stat3_rna import FORECAST
from score_egf_convergence import panel_score
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha


def common_response(donors):
    if len(donors)<2:
        return 0.
    # Nearest-to-zero member of the interval spanned by the signed donor folds.
    return float(np.clip(0.,min(donors),max(donors)))


def run():
    cohorts,hashes=assemble()
    roster=read_json(FORECAST)
    previous_path=RESULTS/"egf_lab_held_early_rna.json.gz"
    previous=read_json(previous_path)
    require(previous["input_sha256"]==hashes,"Original donor data changed")
    labs=sorted({c["lab"] for c in cohorts.values()})
    law={}
    for lab in labs:
        # Fit completely independent source coefficients once. Only nonrecipient groups are used below.
        source={k:v for k,v in cohorts.items() if v["lab"]==lab}
        law[lab]={}
        for g,row in roster["genes"].items():
            times,reads,weights=donor_points(source,None,g)
            if times:
                rates=fit(row["half_minutes"],times,reads,weights,.5)
                law[lab][g]=dict(last=max(times),rates=rates.tolist())
    studies={}
    for name,c in cohorts.items():
        observed={g:v for g,v in c["observed"].items() if g in roster["genes"]}
        models=defaultdict(dict)
        coverage={}
        for g in observed:
            sources={lab:values[g] for lab,values in law.items() if lab!=c["lab"] and g in values}
            basis=kernel(roster["genes"][g]["half_minutes"],c["times"])
            projected={lab:np.log2(1+basis@(np.array(v["rates"])-1)) for lab,v in sources.items()}
            common=[]
            median=[]
            coverage[g]=[]
            for i,t in enumerate(c["times"]):
                contributors={lab:float(v[i]) for lab,v in projected.items() if sources[lab]["last"]>=t}
                common.append(common_response(list(contributors.values())))
                median.append(float(np.median(list(contributors.values()))) if len(contributors)>=2 else 0.)
                coverage[g].append(contributors)
            native=np.asarray(c["native"][g])
            models["native"][g]=native.tolist()
            models["pooled"][g]=previous["studies"][name]["genes"][g]["predicted"]["kinetic_0.5"]
            models["common"][g]=common
            models["median"][g]=median
            models["native_supported"][g]=np.clip(native,np.minimum(common,0.),np.maximum(common,0.)).tolist()
        score=panel_score(observed,models,roster["historical"])
        for panel,ids in (("all",observed),("historical",set(observed)&set(roster["historical"]))):
            score["panels"][panel]["n_nonzero_common"]=sum(any(v!=0 for v in models["common"][g]) for g in ids)
            score["panels"][panel]["nonzero_common_gene_clocks"]=sum(int(np.count_nonzero(models["common"][g])) for g in ids)
        studies[name]=dict(lab=c["lab"],minutes=c["times"],donor_clocks=coverage,**score)
    summaries={}
    for lab in labs:
        group=[v for v in studies.values() if v["lab"]==lab]
        summaries[lab]={p:{k:float(np.mean([v["panels"][p]["mae"][k] for v in group])) for k in group[0]["panels"][p]["mae"]}
                        for p in ("all","historical")}
    return dict(studies=studies,labs=summaries,source_coefficients=law,input_sha256=hashes,
                earlier_fit_sha256=sha(previous_path),plan_sha256=sha(ROOT/"docs/EGF_LAB_CONSENSUS_PLAN.md"),script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    save(RESULTS/"egf_lab_held_consensus.json.gz",run())
