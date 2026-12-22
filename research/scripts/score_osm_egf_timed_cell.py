"""Check whole-cell time/stock convergence and score its EGF and OSM RNA against physical measurements."""
import numpy as np

from fit_early_lab_egf import assemble
from forecast_osm_timed_production import OUT
from score_egf_convergence import panel_score
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def rna_contrasts(cell,minute):
    i=cell["minutes"].index(minute)
    changes={}
    for a,b in (("EGF","PBS"),("OSM","PBS"),("OSM","EGF"),("EGF_OSM","EGF")):
        treated,control=(cell["arms"][arm]["rna_nM"] for arm in (a,b))
        changes[a+"_vs_"+b]={g:[float(np.log2(v[i]/control[g][i]))] for g,v in treated.items()}
    return changes


def run(mode=""):
    paths={k:RESULTS/f"osm_egf_timed_native_{mode}{k}.json.gz" for k in ("standard","tight")}
    model={k:read_json(p) for k,p in paths.items()}
    a,b=model["tight"],model["standard"]
    require(a["native_states"]==b["native_states"]==1198 and len(a["finite_names"])==37 and a["sbml_sha256"]==b["sbml_sha256"],
            "Different native or finite state identities")
    history=read_json(OUT)["historical"]
    worst,drift,chains=0.,0.,0.
    chemistry={}
    for arm,v in a["arms"].items():
        for g,stock in v["rna_nM"].items():
            worst=max(worst,float(max(abs(np.log2(np.array(stock)/b["arms"][arm]["rna_nM"][g])))))
        for model_arm in (v,b["arms"][arm]):
            audit=model_arm["audit"]
            drift=max(drift,max(row["max_abs_drift_M"] for row in audit["conservation"].values()))
            chains=max(chains,max(audit["max_meter_relative_error"].values()))
        clocks=v["audit"]["metabolic_minutes"]
        target=clocks.index(1440)
        chemistry[arm]=dict(reserve_minute=v["audit"]["reserve_crossing_minutes"],last_funded_minute=clocks[-1],
                            at_24h=dict(zip(a["finite_names"],v["finite_states"][target])))
    require(worst<5e-5 and drift<1e-9 and chains<5.e-5,"Native or finite convergence failed")
    changes=rna_contrasts(a,1440)
    reduced=RESULTS/"osm_egf_timed_production_transfer.json.gz"
    measured=read_json(reduced)
    def score(assay,k):
        observations={g:r["observed"] for g,r in assay["genes"].items()}
        alternatives={name:{g:r["predicted"][name] for g,r in assay["genes"].items()} for name in ("timed","one_gain","Gross_observed")}
        return panel_score(observations,dict(integrated=changes[k],**alternatives),history)
    bulk={}
    for short,k in (("EGF","EGF_vs_PBS"),("OSM","OSM_vs_PBS"),("OSM_vs_EGF","OSM_vs_EGF")):
        bulk[k]=score(measured["bulk"][short],k)
    prior=RESULTS/"osm_native_finite_transfer.json.gz"
    combo=read_json(prior)["measured"]["EGF_OSM_vs_EGF"]["median_ratio"]["genes"]
    bulk["EGF_OSM_vs_EGF"]=panel_score({g:r["observed"] for g,r in combo.items()},
        dict(integrated=changes["EGF_OSM_vs_EGF"],previous_integrated={g:r["predicted"]["integrated"] for g,r in combo.items()}),history)
    single={c:{p:score(v,"OSM_vs_EGF") for p,v in records.items()} for c,records in measured["single"].items()}
    cohorts,hashes=assemble()
    early={}
    for name,c in cohorts.items():
        indices=[i for i,t in enumerate(c["times"]) if t in a["minutes"]]
        if not indices:
            continue
        clocks=[c["times"][i] for i in indices]
        obs={g:[v[i] for i in indices] for g,v in c["observed"].items() if g in changes["EGF_vs_PBS"]}
        predicted={}
        for g in obs:
            ef=a["arms"]["EGF"]["rna_nM"][g]
            predicted[g]=[float(np.log2(ef[a["minutes"].index(t)]/ef[0])) for t in clocks]
        early[name]=dict(minutes=clocks,**panel_score(obs,dict(integrated=predicted),history))
    hashes.update({p.name:sha(p) for p in [*paths.values(),reduced,prior]})
    return dict(bulk=bulk,single=single,early_EGF=early,chemistry=chemistry,worst_rna_log2=worst,max_conserved_drift_M=drift,
                max_chain_discrepancy=chains,source_sha256=hashes)


if __name__=="__main__":
    save(RESULTS/"osm_egf_timed_native_transfer.json.gz",run())
