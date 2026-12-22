"""Score unseen genes and two unseen replicate pairs after a fixed RNA panel pilot."""
import argparse
from pathlib import Path

import numpy as np

from smad_transfer_v2 import normalized_counts, save, sha
from smad_transfer_v2_pilot import PRIMARY
from smad_transfer_v2_score import counts, rows_for_ids, tpm


def targets(matrix, study):
    threshold,pseudo=(10.,.5) if study=="Uppsala" else (1.,.1)
    # The common panel across all rotations must pass the two held-control checks in every rotation.
    good=matrix[:,:3].min(axis=1)>=threshold
    measured=[];reference=[]
    for i in range(3):
        hold=[r for r in range(3) if r!=i];ix=hold+[r+3 for r in hold]
        h=matrix[:,ix];p=matrix[:,[i,i+3]]
        if study=="Uppsala":
            h=normalized_counts(h,"median")
            p=normalized_counts(p,"median")
        measured.append(np.log2((h[:,2:].mean(1)+pseudo)/(h[:,:2].mean(1)+pseudo)))
        reference.append(np.log2((p[:,1]+pseudo)/(p[:,0]+pseudo)))
    return good,np.array(measured),np.array(reference)


def summarize(predictions,methods,observed):
    errors=np.abs(predictions-observed[:,None,:]).mean(axis=0)
    i=methods.index(PRIMARY); gain=errors-errors[i]
    rng=np.random.default_rng(300358);bootstrap=[]
    for _ in range(40):
        ix=rng.integers(gain.shape[1],size=(50,gain.shape[1]))
        bootstrap.append(gain[:,ix].mean(axis=-1))
    ci=np.quantile(np.concatenate(bootstrap,axis=1),[.025,.975],axis=1)
    summary={}
    for k,m in enumerate(methods):
        corrs=[float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 else 0.
               for x,y in zip(predictions[:,k],observed)]
        summary[m]=dict(mae=float(errors[k].mean()),primary_gain=float(gain[k].mean()),gain_95=ci[:,k].tolist(),
                        correlation=float(np.mean(corrs)),rotation_mae=np.abs(predictions[:,k]-observed).mean(axis=1).tolist())
    return summary


def score(study,folder,b):
    axis,matrix=counts(folder) if study=="Uppsala" else tpm(folder)
    good,obs,ref=targets(matrix,study)
    genes=list(b["genes"]); mapping=rows_for_ids(genes,axis);excluded=set(b["all_excluded_ids"])
    keep=[i for i,g in enumerate(genes) if g not in excluded and g in mapping and good[mapping[g]]]
    ix=[mapping[genes[i]] for i in keep]
    if len(keep)<1000:raise ValueError("Insufficient disjoint readout genes")
    predictions=np.stack([b[study+str(rep)][:,keep] for rep in range(3)])
    methods=list(b["methods"])
    summary=summarize(predictions,methods,obs[:,ix])
    correlations=[float(np.corrcoef(x,y)[0,1]) for x,y in zip(ref[:,ix],obs[:,ix])]
    return dict(genes=[genes[i] for i in keep],observed=obs[:,ix].tolist(),
                held_indices=[[1,2],[0,2],[0,1]],pilot_counts=[len(b[study+str(rep)+"_pilot"]) for rep in range(3)],
                methods=summary,full_measured_reference=dict(mae=float(np.abs(ref[:,ix]-obs[:,ix]).mean()),
                    rotation_mae=np.abs(ref[:,ix]-obs[:,ix]).mean(axis=1).tolist(),correlation=float(np.mean(correlations))),
                source_count_rows=len(axis),evaluated=len(keep))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("forecast","receivers","out"):p.add_argument(arg,type=Path)
    p.add_argument("expected_sha")
    args=p.parse_args()
    if sha(args.forecast)!=args.expected_sha:raise ValueError("Changed frozen pilot predictions")
    with np.load(args.forecast,allow_pickle=False) as bank:
        out={s:score(s,args.receivers,bank) for s in ("Uppsala","Jeong")}
    save(args.out,dict(studies=out,sealed_forecast_sha256=args.expected_sha,scorer_sha256=sha(__file__)))
