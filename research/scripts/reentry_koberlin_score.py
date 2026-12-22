"""Extract the Köberlin vehicle readouts and evaluate precomputed human-cell forecasts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from fit_pip3_a66_transfer import workbook_cells

BOOK="273e1ec788cb4908d30a52e8a026a4cf6089002d7b804afd21d24c4d389e23a2"
LOCK="3bb108ef40b1f6df422f68c710e30e83a2e140c0cd3994779d7ff43428de3031"
IMAGES={"koberlin-fig1.jpg":"a231efe1aebf889bf9284f94f219f76f8b6b3ff70348266235b18cbe492e4e56",
        "koberlin-fig6.jpg":"2a85b5248c124def90e00663ec49835d4d7cfa560fdcdeb8e80a9cce526d32e8"}


def score(folder, pred):
    for p,h in [(folder/"koberlin-source.xlsx",BOOK),(pred,LOCK),*[(folder/k,v) for k,v in IMAGES.items()]]:
        if sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError("Unexpected published source or forecast")
    p=folder/"koberlin-source.xlsx"
    first,six=[workbook_cells(p,k) for k in ("Fig. 1","Fig. 6")]
    assert [first[k] for k in ("C3","F3","I3","B4","B26","C26")]==["G1","S","G2","DMSO","DMSO EGF","DMSO GM"]
    assert [six[k] for k in ("B14","C14")]==["DMSO EGF","DMSO GM"]
    observed={"G1":[first[c+"4"] for c in "CDE"],"S":[first[c+"4"] for c in "FGH"],
              "G2M":[first[c+"4"] for c in "IJK"],"EdU_EGF":[first["B"+str(i)] for i in (27,28)],
              "EdU_full":[first["C"+str(i)] for i in (27,28)],
              "pRB_EGF":[six["B"+str(i)] for i in (15,16,17)],
              "pRB_full":[six["C"+str(i)] for i in (15,16,17)]}
    means={k:float(np.mean(v)) for k,v in observed.items()}
    f=json.loads(gzip.decompress(pred.read_bytes()))
    ix=f["hours"].index(20)
    rows,ph={},{}
    for k,v in f["pRB"].items():
        family,medium,mode=k.split("/")
        if medium!="EGF":continue
        rb=[v[ix],f["pRB"][family+"/full/unadjusted"][ix]]
        rows[family+"/"+mode]={"predicted":rb,"absolute_error_pp":np.abs(np.array(rb)-[means["pRB_EGF"],means["pRB_full"]]).tolist()}
    for k,v in f["phase"].items():
        family,medium,mode=k.split("/")
        if medium!="EGF":continue
        forecast={q:v[q][ix] for q in ("G1","S","G2M")}
        forecast.update(EdU_EGF=v["EdU15"][ix],EdU_full=f["phase"][family+"/full/unadjusted"]["EdU15"][ix])
        ph[family+"/"+mode]={"predicted":forecast,"absolute_error_pp":{q:abs(y-means[q]) for q,y in forecast.items()}}
    for k,rb in {"Worster_ligand_donor":[f["worster_pRB"][c] for c in ("EGF","full")],
                 "Min_complete_refeed":[84.56,84.56],"constant_half":[50.,50.],"all_quiescent":[0.,0.]}.items():
        rows[k]={"predicted":rb,"absolute_error_pp":np.abs(np.array(rb)-[means["pRB_EGF"],means["pRB_full"]]).tolist()}
    for k,prior in {"Waters_nearest_clock_interpolation":f["waters_direct_20h_phase"],
                    "all_quiescent":{"G1":100,"S":0,"G2M":0}}.items():
        forecast={**prior,"EdU_EGF":prior["S"],"EdU_full":prior["S"]}
        ph[k]={"predicted":forecast,"absolute_error_pp":{q:abs(y-means[q]) for q,y in forecast.items()}}
    for d in rows.values():
        d["two_medium_mae_pp"]=float(np.mean(d["absolute_error_pp"]))
    for d in ph.values():
        d["phase_macro_mae_pp"]=float(np.mean([d["absolute_error_pp"][k] for k in ("G1","S","G2M")]))
        d["two_medium_EdU_mae_pp"]=float(np.mean([d["absolute_error_pp"][k] for k in ("EdU_EGF","EdU_full")]))
    return {"forecasts_sha256":LOCK,"workbook_sha256":BOOK,"observed_replicates":observed,"mean_percent":means,"pRB":rows,"phase":ph,
            "independent_printed_checks":{"Fig6B_EGF_pRB_mean_SD":[55.3,8.2],"Fig1B_EGF_EdU_mean_SD":[25.2,4.8]},
            "interpretation":"G2 DNA content approximates G2/M. Unclassified fractions in Fig. 1C retained. Fig1B and 1C and the two pRB panels may share source wells; keep their summaries separate."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","forecast","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(score(a.source,a.forecast),allow_nan=False,sort_keys=True,indent=2)+"\n")
