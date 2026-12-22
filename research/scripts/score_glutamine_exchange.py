"""Separate glutamine uptake and extracellular decay approximations across four human-cell studies."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from exchange_adaptive_reference import mM, tables
from exchange_growth_capacity import growth_rates, substrate
from score_exchange_breast_transfer import PAGES, forecast, read
from score_exchange_reference_transfer import HEK_FILE, HEK_TIMES, HU_FILE, HU_TIMES, hek, huijer, save


def medium_decay(times, levels, future, growth, decay=.0031):
    """Fit C(t)=C0 exp(-kt)+v exp(-kt) integral exp((g+k)t) dt, using mM residuals."""
    age=np.asarray([*times,future])-times[0]
    remaining=np.exp(-decay*age)
    combined=growth+decay
    exposure=np.expm1(combined*age)/combined if combined else age
    design=np.column_stack([remaining,remaining*exposure])
    fit,_,rank,_=np.linalg.lstsq(design[:-1],levels,rcond=None)
    if rank!=2:
        raise ValueError("Two distinct input clocks are required")
    return max(0.,float(design[-1]@fit))


def run(source,results):
    rows=[]
    def add(study,arm,rep,t,y,future,observed,growth):
        predictions={"persistence":float(y[-1]), "linear":substrate(t,y,future,0.,0.),
                     "proportional_no_growth":substrate(t,y,future,0.,float("inf")),
                     "constant_cell_uptake":substrate(t,y,future,growth,0.),
                     "proportional_cell_uptake":substrate(t,y,future,growth,float("inf")),
                     "medium_hydrolysis_and_constant_cell_uptake":medium_decay(t,y,future,growth)}
        rows.append(dict(study=study,arm=arm,rep=rep,hour=future,observed_mM=observed,predictions=predictions))
    old=json.load(gzip.open(results/"mcf10a_metabolic_multitask.json.gz"))
    for arm,measures in old["observed_concentration"].items():
        g=measures["glutamine"]
        add("Brodsky_MCF10A",arm,None,[0,24],[3.,g["early"]],48,g["late"],old["growth_sensitivity"][arm]["early_counts"]["growth_per_hour"])
    for cell in PAGES:
        for arm,early in read(source,cell,24).items():
            g=forecast(cell,arm,early)["growth_per_h"]
            add("Brodsky_other_lines",cell+"_"+arm,None,[0,24],[3.,early["glutamine"]],48,read(source,cell,48)[arm]["glutamine"],g)
    h,n=huijer(source/HU_FILE)
    k,kn=hek(source/HEK_FILE,False)
    ko,_=hek(source/HEK_FILE,True)
    for c in ko:
        k[c]=np.concatenate([k[c],ko[c]],axis=2)
    for study,curves,control,clock,index,rate in (("Huijer",h,"E_0",HU_TIMES,n.index("Gln"),.0486),
                                      ("Perez",k,"Control",HEK_TIMES,kn.index("GLN"),0.)):
        for arm,y in curves.items():
            if arm!=control:
                for rep,values in enumerate(y[index]):
                    for j in (3,4):
                        add(study,arm,rep+1,clock[:3],values[:3],clock[j],values[j],rate)
    ldata=tables(source)
    rates=growth_rates(source)
    liver=json.load(gzip.open(results/"exchange_liver_frozen.json.gz"))
    for row in liver["rows"]:
        if row["nutrient"]=="Glutamine":
            cell,arm=row["cell"],row["glucose"]
            curve=ldata[cell][arm,"Glutamine"]
            t=[a for a,b in row["early_pairs"]]
            future=row["recipient_time"]
            add("Nilsson_"+row["horizon"],cell+"_"+arm,None,t,[mM(curve[a]) for a in t],future,mM(curve[future]),rates[cell,arm])
    scores={}
    for study in sorted({r["study"] for r in rows}):
        panel=[r for r in rows if r["study"]==study]
        scores[study]={"n":len(panel),"mae_mM":{method:mean(abs(r["predictions"][method]-r["observed_mM"]) for r in panel)
                                                    for method in panel[0]["predictions"]}}
    return {"scores":scores,"rows":rows}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    args=cli.parse_args()
    save(args.results/"exchange_glutamine_ablation.json.gz",run(args.source,args.results))
