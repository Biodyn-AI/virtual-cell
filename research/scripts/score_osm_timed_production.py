"""Evaluate frozen timed synthesis through bulk and single-cell 24-hour RNA readouts and early EGF."""
import numpy as np

from fit_early_lab_egf import assemble
from forecast_osm_egf_convergence import COMBINED
from forecast_osm_stat3_rna import FORECAST
from forecast_osm_timed_production import OUT
from score_egf_convergence import panel_score
from score_flat90_transfer import RESULTS,read_json,require,save,sha

SEAL="1dadf3cec2a0eaad622aa6cc65301b7a6e235ac8b2e0524cd2413f4036d39b05"


def run():
    require(sha(OUT)==SEAL,"Changed timed RNA calibration")
    forecast=read_json(OUT)
    osm=read_json(FORECAST)
    egf=read_json(COMBINED)
    source=RESULTS/"osm_stat3_bulk_transfer.json.gz"
    bulk=read_json(source)["methods"]["median_ratio"]["comparisons"]
    single=RESULTS/"osm_single_cell_author_phase.json.gz"
    cells=read_json(single)["reports"]
    clock=forecast["minutes"].index(1440)
    old=egf["minutes"].index(1440)
    models={}
    for ligand in ("OSM","EGF"):
        models[ligand]={name:{} for name in ("timed","one_gain","Gross_observed")}
        for g,row in forecast["genes"].items():
            reference=osm["genes"][g]
            obs=reference["observed_log2"][0] if ligand=="OSM" else egf["genes"][g]["observed_EGF"][0]
            models[ligand]["timed"][g]=[row[ligand]["log2"][clock]]
            models[ligand]["one_gain"][g]=[egf["genes"][g][ligand][old]]
            models[ligand]["Gross_observed"][g]=[float(np.mean(obs)) if reference["eligible"] else 0.]
    models["OSM_vs_EGF"]={k:{g:[v[0]-models["EGF"][k][g][0]] for g,v in table.items()} for k,table in models["OSM"].items()}
    bulk_scores={}
    osm_block=bulk["OSM_vs_PBS"]["genes"]
    diff=bulk["OSM_vs_EGF"]["genes"]
    for kind,obs in (("OSM",{g:[v["observed"]] for g,v in osm_block.items()}),
                     ("EGF",{g:[v["observed"]-diff[g]["observed"]] for g,v in osm_block.items()}),
                     ("OSM_vs_EGF",{g:[v["observed"]] for g,v in diff.items()})):
        bulk_scores[kind]=panel_score(obs,models[kind],forecast["historical"])
    single_scores={c:{p:panel_score({g:r["observed"] for g,r in block[p]["genes"].items()},models["OSM_vs_EGF"],forecast["historical"])
                      for p in ("all","matched_marginal","standardized")} for c,block in cells.items()}
    cohorts,hashes=assemble()
    early={}
    for name,c in cohorts.items():
        obs={g:v for g,v in c["observed"].items() if g in forecast["genes"]}
        ix=[forecast["minutes"].index(t) for t in c["times"]]
        native={g:c["native"][g] for g in obs}
        timed={g:np.asarray(forecast["genes"][g]["EGF"]["log2"])[ix].tolist() for g in obs}
        early[name]=dict(lab=c["lab"],minutes=c["times"],**panel_score(obs,dict(timed=timed,native=native),forecast["historical"]))
    hashes.update({p.name:sha(p) for p in (source,single,COMBINED,FORECAST)})
    return dict(bulk=bulk_scores,single=single_scores,early_EGF=early,forecast_sha256=SEAL,input_sha256=hashes)


if __name__=="__main__":
    save(RESULTS/"osm_egf_timed_production_transfer.json.gz",run())
