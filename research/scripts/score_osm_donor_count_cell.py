"""Evaluate fragment-supported native RNA promoters, including published-count threshold sensitivities."""
from forecast_osm_egf_donor_counts import COUNTS
from forecast_osm_timed_production import OUT
from score_egf_convergence import panel_score
from score_flat90_transfer import RESULTS,read_json,save,sha
from score_osm_egf_timed_cell import run,rna_contrasts


def calculate():
    primary=run("fragments10_")
    previous=RESULTS/"osm_egf_timed_native_transfer.json.gz"
    orig=read_json(previous)
    sources={n:RESULTS/f"osm_egf_timed_native_{n}_tight.json.gz" for n in ("fragments20","TPM1")}
    alternative={k:rna_contrasts(read_json(p),1440) for k,p in sources.items()}
    weak=read_json(COUNTS)["genes"]
    history=read_json(OUT)["historical"]
    def compare(k,score,parent):
        obs={g:r["observed"] for g,r in score["genes"].items()}
        predicted={"original":{g:r["predicted"]["integrated"] for g,r in parent["genes"].items()},
                   "fragments10":{g:r["predicted"]["integrated"] for g,r in score["genes"].items()},
                   **{s:v[k] for s,v in alternative.items()}}
        outcome=panel_score(obs,predicted,history)
        outcome["low_basal"]={g:outcome["genes"].get(g) for g in weak}
        return outcome
    bulk={k:compare(k,v,orig["bulk"][k]) for k,v in primary["bulk"].items()}
    single={c:{p:compare("OSM_vs_EGF",v,orig["single"][c][p]) for p,v in cond.items()} for c,cond in primary["single"].items()}
    sources.update(counts=COUNTS,first_native=previous)
    return dict(primary=primary,bulk=bulk,single=single,input_sha256={p.name:sha(p) for p in sources.values()})


if __name__=="__main__":
    save(RESULTS/"osm_egf_count_native_transfer.json.gz",calculate())
