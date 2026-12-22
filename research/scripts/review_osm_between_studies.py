"""Test a common ligand-specific RNA change between independent physical collections."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecast_osm_egf_convergence import COMBINED
from forecast_osm_stat3_rna import FORECAST
from review_egf_lab_consensus import common_response
from score_egf_convergence import panel_score
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha


def transfer(donors,receiver,genes):
    sources={k:v for k,v in donors.items() if k!=receiver}
    require(len(sources)==2,"Expected two independent donor collections")
    forecasts=defaultdict(dict)
    for gene in genes:
        available=[v[gene] for v in sources.values() if gene in v]
        forecasts["common"][gene]=[common_response(available)]
        forecasts["donor_mean"][gene]=[float(np.mean(available)) if len(available)==2 else 0.]
        for name,values in sources.items():
            forecasts[name][gene]=[values.get(gene,0.)]
    return dict(forecasts)


def run():
    bulk=RESULTS/"osm_stat3_bulk_transfer.json.gz"
    single=RESULTS/"osm_single_cell_author_phase.json.gz"
    source=read_json(FORECAST)
    paired=read_json(COMBINED)
    cells=read_json(single)["reports"]
    br=read_json(bulk)["methods"]["median_ratio"]["comparisons"]["OSM_vs_EGF"]["genes"]
    bulk_read={g:r["observed"] for g,r in br.items()}
    # Subtract matched within-block log ratios; the same PBS amounts and pseudocount cancel exactly.
    gross={g:float(np.mean(np.array(row["observed_log2"][0])-paired["genes"][g]["observed_EGF"][0]))
           for g,row in source["genes"].items() if row["eligible"]}
    donors={"Gross":gross,"bulk":bulk_read,"single":{g:row["observed"][0] for g,row in cells["shSCR"]["all"]["genes"].items()}}
    scores={}
    def evaluate(receiver,observed):
        forecast=transfer(donors,receiver,observed)
        report=panel_score({g:[v] for g,v in observed.items()},forecast,source["historical"])
        report["donors"]=[name for name in donors if name!=receiver]
        report["prediction_coverage"]={panel:dict(nonzero=sum(forecast["common"][g][0]!=0 for g in genes),
            two_donor=sum(all(g in donors[name] for name in report["donors"]) for g in genes))
            for panel,genes in (("all",observed),("historical",set(observed)&set(source["historical"])))}
        return report
    for name,values in donors.items():
        scores[name]=evaluate(name,values)
    conditional={}
    for genotype,reports in cells.items():
        conditional[genotype]={k:evaluate("single",{g:row["observed"][0] for g,row in reports[k]["genes"].items()})
                               for k in ("all","matched_marginal","standardized")}
    inputs={p.name:sha(p) for p in (bulk,single,FORECAST,COMBINED)}
    return dict(studies=scores,conditional=conditional,input_sha256=inputs,
                plan_sha256=sha(ROOT/"docs/OSM_EGF_BETWEEN_STUDIES.md"),script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    save(RESULTS/"osm_egf_held_study_transfer.json.gz",run())
