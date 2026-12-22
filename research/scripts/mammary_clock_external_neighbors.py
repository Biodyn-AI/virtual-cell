"""Compare frozen Min readouts to empirical peers in identical observations."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from daughter_reporter_history import eligible, equal_weights, neighbors
from lineage_clock import load, save
from mammary_clock_external import sha
from rb_inheritance_transfer import metrics


def age_probability(donors,receivers):
    weights=equal_weights(donors)
    y=np.array([d["y"] for d in donors],float)
    ages=np.array([d["age"] for d in donors])
    prior=np.average(y,weights=weights)
    risk={a:(np.sum(weights[ages==a]*y[ages==a])+2*prior)/(weights[ages==a].sum()+2) for a in np.unique(ages)}
    return np.array([risk.get(r["age"],prior) for r in receivers])


def held_group_age(receivers):
    relevant=defaultdict(list)
    for r in receivers:
        relevant[r["age"],r["group"]].append(r["event"])
    forecasts=[]
    for r in receivers:
        events=[v for (a,g),ys in relevant.items() if a==r["age"] and g!=r["group"] for v in ys]
        # Jeffreys smoothing covers zero risk and held ages with no supporting cells.
        forecasts.append((.5+sum(events))/(1+len(events)))
    return np.array(forecasts)


def evaluate(ledger, history, source):
    rows=[dict(r,prior_cdk2=r["cdk2_prior"],hour=0,active=False) for r in ledger["rows"]
          if r["cdk2"] is not None and r["cdk2_prior"] is not None]
    reference=history["scenarios"]["primary"]["predictions"]
    if [(r["id"],r["age"],r["event"]) for r in rows] != [(r["id"],r["age"],r["event"]) for r in reference]:
        raise ValueError("Mismatched target support")
    donors=eligible([r for group in source["groups"].values() for r in group],False)
    complete={r["id"] for r in donors if r["y"]}
    def key(r):
        return r["age"], round(r["cdk2"],5), round(r["prior_cdk2"],5)
    donor_keys={key(r) for r in donors}
    shared=[(r["id"],r["age"]) for r in rows if key(r) in donor_keys]
    pred={f"frozen_{k}": np.array([r["probabilities"][k] for r in reference]) for k in ["age","level","velocity"]}
    for label,pool in [("all",donors),("witnessed",[r for r in donors if r["id"] in complete])]:
        pred[f"{label}_age"]=age_probability(pool,rows)
        for mode in ["level","velocity"]:
            pred[f"{label}_neighbor_{mode}"]=neighbors(pool,rows,mode,False)
    pred["other_Arora_groups_age"]=held_group_age(rows)
    truth=np.array([r["event"] for r in rows],bool)
    ages=np.array([r["age"] for r in rows]);groups=np.array([r["group"] for r in rows])
    def summarize(mask):
        return {k:metrics(truth[mask],v[mask]) for k,v in pred.items()}
    counts=defaultdict(float); pairs=0
    for age in np.unique(ages):
        for group in np.unique(groups):
            sample=(ages==age)&(groups==group)
            pos,neg=sample&truth,sample&~truth
            pairs+=int(pos.sum()*neg.sum())
            for name,v in pred.items():
                dif=v[pos,None]-v[None,neg]
                counts[name]+=np.count_nonzero(dif>0)+.5*np.count_nonzero(dif==0)
    # Paired uncertainty is over the exported cell identities, preserving all
    # decisions from each cell and each release group's number of identities.
    selected=["all_neighbor_velocity","all_neighbor_level","witnessed_neighbor_level","other_Arora_groups_age"]
    intervals={}
    for alternative in selected:
        dif=(truth-pred[alternative])**2-(truth-pred["frozen_velocity"])**2
        rng=np.random.default_rng(28514656)
        total, weight=np.zeros(2000),np.zeros(2000)
        for group in np.unique(groups):
            by_cell=defaultdict(list)
            for i,r in enumerate(rows):
                if r["group"]==group:
                    by_cell[r["id"]].append(i)
            cells=list(by_cell.values())
            draws=rng.integers(0,len(cells),size=(2000,len(cells)))
            total+=np.array([dif[ix].sum() for ix in cells])[draws].sum(axis=1)
            weight+=np.array([len(ix) for ix in cells])[draws].sum(axis=1)
        intervals[alternative]=np.quantile(total/weight,[.025,.975]).tolist()
    return {"eligible_donor_rows":len(donors),"eligible_donor_cells":len({r["id"] for r in donors}),
            "witnessed_donor_cells":len(complete),"witnessed_donor_rows":sum(r["id"] in complete for r in donors),
            "shared_matched_age_both_signals_at_five_decimals":shared, "n":len(rows),"events":int(truth.sum()),
            "all":summarize(np.ones(len(truth),bool)),"by_age":{str(h):summarize(ages==h) for h in np.unique(ages)},
            "by_group":{g:summarize(groups==g) for g in np.unique(groups)},"matched_pairs":pairs,"frozen_velocity_brier_gain_bootstrap":intervals,
            "matched_auc":{k:v/pairs for k,v in counts.items()} if pairs else {},
            "predictions":[{"id":r["id"],"age":r["age"],**{name:float(p[i]) for name,p in pred.items()}} for i,r in enumerate(rows)]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("ledger","history","donors","output"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    score=evaluate(load(a.ledger),load(a.history),load(a.donors))
    score["sha256"]={p.name:sha(p) for p in [a.ledger,a.history,a.donors]}
    save(a.output,score)
