"""Compare the integrated OSM RNA and finite trajectories to the physical McLean cultures."""
from pathlib import Path

import numpy as np

from score_egf_convergence import panel_score
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def run():
    sources={k:RESULTS/v for k,v in dict(tight="osm_native_finite_tight.json.gz", standard="osm_native_finite_standard.json.gz",
                bulk="osm_stat3_bulk_transfer.json.gz", forecast="osm_stat3_rna_forecast.json.gz").items()}
    document={k:read_json(p) for k,p in sources.items()}
    cell, other = document["tight"],document["standard"]
    require(cell["sbml_sha256"]==other["sbml_sha256"] and cell["native_states"]==1198 and len(cell["finite_names"])==37,
            "Model or state dimension differs across tolerances")
    precision,drift,meters=[],[],[]
    for arm,a in cell["arms"].items():
        for g,stock in a["rna_nM"].items():
            precision.append(max(abs(np.log2(np.asarray(stock)/other["arms"][arm]["rna_nM"][g]))))
        for case in (a,other["arms"][arm]):
            drift.extend(x["max_abs_drift_M"] for x in case["audit"]["conservation"].values())
            meters.extend(case["audit"]["max_meter_relative_error"].values())
    require(max(precision)<5e-5 and max(drift)<1e-9 and max(meters)<5e-5,"Model convergence or conservation failed")
    measured, chemistry={},{}
    for drug,control in (("OSM","PBS"), ("EGF_OSM","EGF")):
        key=drug+"_vs_"+control
        treated,vehicle=(cell["arms"][k] for k in (drug,control))
        predictions={g:[float(np.log2(v[-1]/vehicle["rna_nM"][g][-1]))] for g,v in treated["rna_nM"].items()}
        measured[key]={}
        for method,assay in document["bulk"]["methods"].items():
            rows=assay["comparisons"][key]["genes"]
            measured[key][method]=panel_score({g:[v["observed"]] for g,v in rows.items()},
                    dict(integrated=predictions,reduced={g:[v["predictions"]["pSTAT3"]] for g,v in rows.items()}),
                    document["forecast"]["historical"])
        chemistry[key]={name:dict(OSM=treated["finite_states"][-1][i],control=vehicle["finite_states"][-1][i],
                    fold=treated["finite_states"][-1][i]/vehicle["finite_states"][-1][i])
                    for i,name in enumerate(cell["finite_names"]) if vehicle["finite_states"][-1][i]>0}
    return dict(measured=measured,chemistry=chemistry,max_abs_rna_log2=float(max(precision)),
                max_pool_drift_M=max(drift),max_meter_relative_error=max(meters),source_sha256={k:sha(p) for k,p in sources.items()})


if __name__=="__main__":
    save(RESULTS/"osm_native_finite_transfer.json.gz",run())
