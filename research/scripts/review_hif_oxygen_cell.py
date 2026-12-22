"""Read the paired native low-oxygen studies and verify numerical conservation and RNA accuracy."""
import numpy as np

from forecast_hif_oxygen_rna import OUT
from score_egf_convergence import panel_score
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def run():
    paths={g:RESULTS/f"hif_oxygen_native_{g}.json.gz" for g in ("standard","tight")}
    tight,standard=(read_json(paths[k]) for k in ("tight","standard"))
    require(tight["sbml_sha256"]==standard["sbml_sha256"] and tight["native_states"]==1198 and len(tight["finite_names"])==37,"Cell identity changed")
    physical=RESULTS/"hif_oxygen_rna_transfer.json.gz"
    assay=read_json(physical)["studies"]["MCF10A"]["methods"]
    historical=read_json(OUT)["historical"]
    worst,drift=0.,0.
    contexts={}
    for c,record in tight["runs"].items():
        condition=record["arms"]
        rough=standard["runs"][c]["arms"]
        predicted={g:[float(np.log2(v[-1]/condition["20pct"]["rna_nM"][g][-1]))] for g,v in condition["1pct"]["rna_nM"].items()}
        for arm,x in condition.items():
            for g,y in x["rna_nM"].items():
                worst=max(worst,float(max(abs(np.log2(np.array(y)/rough[arm]["rna_nM"][g])))))
            drift=max(drift,max(t["max_abs_drift_M"] for t in x["audit"]["conservation"].values()))
        scores={}
        for k,r in assay.items():
            obs={g:z["observed"] for g,z in r["genes"].items()}
            reference={g:z["predicted"]["wild_type"] for g,z in r["genes"].items()}
            scores[k]=panel_score(obs,dict(integrated=predicted,reduced=reference),historical)
        contexts[c]=dict(scores=scores,reserve={arm:v["audit"]["reserve_crossing_minutes"] for arm,v in condition.items()})
    require(worst<5e-5 and drift<1e-9,"Oxygen replay did not converge")
    return dict(contexts=contexts,max_rna_log2=worst,max_conserved_drift_M=drift,source_sha256={p.name:sha(p) for p in [*paths.values(),physical]})


if __name__=="__main__":
    save(RESULTS/"hif_oxygen_native_transfer.json.gz",run())
