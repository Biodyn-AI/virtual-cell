"""Reconstruct where the earlier-clock ranking diverged from the already opened Nutlin forecast."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p53_feedback import scales
from repeat_p53_nutlin_source import PRIMARY
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json

def audit(folder):
    final=json.loads((folder/"held_results.json").read_text())
    chosen=final["nominee"]; reports={}
    for group in PRIMARY:
        g=group+"_native"
        paths=[folder/(g+"_"+suffix+".npz") for suffix in ("early","conventional","outcomes")]
        with np.load(paths[0],allow_pickle=False) as x,np.load(paths[1],allow_pickle=False) as f,np.load(paths[2],allow_pickle=False) as y:
            ids=x["ids"];z=x["early"];names=f["names"].tolist();fields=x["field"]
            if not all(np.array_equal(ids,other["ids"]) for other in (f,y)):raise ValueError(g)
            table={}
            for n in (11,13,15,16,19):
                if n==19:target=y["target"];observed=y["observed"]
                else:target=z[:,n+2];observed=np.ones(len(ids),bool)
                width=scales(z[:,:n])[observed];end=z[observed,n-1]
                outcome=(target[observed]-end)/width
                predicted=(f["n"+str(n)][observed]-end[:,None])/width[:,None]
                error=abs(predicted-outcome[:,None]);levels=np.unique(fields[observed])
                means=np.stack([error[fields[observed]==k].mean(axis=0) for k in levels]).mean(axis=0)
                table[str(n)]=dict(target_minutes=int(360+(n+2)*40),scored=int(observed.sum()),
                    methods=dict(zip(names,means.tolist(),strict=True)),mean_scaled_observed_change=float(outcome.mean()),
                    mean_scaled_predicted_change=dict(zip(names,predicted.mean(axis=0).tolist(),strict=True)),
                    scaled_bias=dict(zip(names,(predicted-outcome[:,None]).mean(axis=0).tolist(),strict=True)),
                    direction_accuracy=dict(zip(names,((np.sign(predicted)==np.sign(outcome[:,None])).mean(axis=0)).tolist(),strict=True)))
            if not all(np.isclose(table["19"]["methods"][m],final["acquisitions"][g]["methods"][m]["normalized"]) for m in names):
                raise ValueError("Held conventional scores were not reproduced")
        reports[g]=table
    comparison={}
    for label,groups in (("harvard",[PRIMARY[0]+"_native"]),("bethesda",[g+"_native" for g in PRIMARY[1:]])):
        summary={}
        for origin in ("11","13","15","16","19","historical_mean"):
            times=[origin] if origin!="historical_mean" else ["11","13","15","16"]
            means=np.mean([[list(reports[g][t]["methods"].values()) for g in groups] for t in times],axis=(0,1))
            pred=np.mean([[list(reports[g][t]["mean_scaled_predicted_change"].values()) for g in groups] for t in times],axis=(0,1))
            obs=np.mean([[reports[g][t]["mean_scaled_observed_change"] for g in groups] for t in times])
            j=names.index(chosen);b=min((i for i in range(len(names)) if i!=j),key=lambda i:means[i])
            direct=names.index("phase_boosting")
            row=dict(rank=1+int(sum(means<means[j])),chosen=float(means[j]),best=names[b],best_error=float(means[b]),
                 direct_relative=float(means[j]/means[direct]),observed_change=float(obs),chosen_change=float(pred[j]),best_change=float(pred[b]))
            summary[origin]=row
        comparison[label]=summary
    return dict(nominee=chosen,source_results=digest(folder/"held_results.json"),lab_comparisons=comparison,groups=reports)


if __name__=="__main__":
    d=Path(sys.argv[1]);save_json(d/"temporal_review.json",audit(d))
