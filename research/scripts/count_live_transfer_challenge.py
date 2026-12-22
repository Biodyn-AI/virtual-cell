"""Test calibrated risk of sharp loss from live counts against historical dose references."""
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize, isotonic_regression
from scipy.special import expit

from count_live_transfer import (aliases, candidates, event_metrics, features, fold, harvard_rows,
                                 live_screens, load, match_name, neighbors, save, stanford_rows)


def fit_logit(x,y):
    x, y = np.asarray(x), np.asarray(y,float)
    center,scale=x.mean(0),np.maximum(x.std(0),1e-6)
    a=np.c_[np.ones(len(x)),np.clip((x-center)/scale,-5,5)]
    def objective(beta):
        logits=a@beta
        return (np.logaddexp(0.,logits).sum()-y@logits+beta[1:]@beta[1:],
                a.T@(expit(logits)-y)+np.r_[0.,2*beta[1:]])
    initial=np.zeros(a.shape[1])
    initial[0]=np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
    opt=minimize(objective,initial,jac=True,method="L-BFGS-B",options={"ftol":1e-12,"maxiter":300})
    if not opt.success:
        raise ValueError(opt.message)
    return center,scale,opt.x


def apply_logit(model,xx):
    center,scale,beta=model
    test=np.c_[np.ones(len(xx)),np.clip((np.asarray(xx)-center)/scale,-5,5)]
    return expit(test@beta)


def calibrated_logit(x,y,xx):
    return apply_logit(fit_logit(x,y),xx)


def classifications(train,test):
    x,xx=[np.array([features(r) for r in rs]) for rs in (train,test)]
    z,zz=[np.array([np.diff(np.log2(np.asarray(r["live"])[::2]+1)) for r in rs]) for rs in (train,test)]
    y=np.array([r["event"] for r in train])
    yn=np.array([r["change"] for r in train])
    _,prob=neighbors(x,yn,xx,y)
    out={"shape_neighbors":prob,"three_slopes":calibrated_logit(z,y,zz),
         "all_shape_logit":calibrated_logit(x,y,xx)}
    for n,h in enumerate((8,16,24),1):
        rx=z[:,-n:].sum(1);target=zz[:,-n:].sum(1)
        out[f"slope{h}"]=calibrated_logit(rx[:,None],y,target[:,None])
        if h==16:
            # Collapse duplicate abscissae before applying monotonicity.
            coords, ix, counts=np.unique(rx,return_inverse=True,return_counts=True)
            positives=np.bincount(ix,weights=y)
            model=isotonic_regression(positives/counts,weights=counts,increasing=False).x
            out["monotone_slope16"]=np.interp(target,coords,model)
    out["half_neighbors_slopes"]=(out["shape_neighbors"]+out["three_slopes"])/2
    out["prevalence"]=np.full(len(test),(y.sum()+.5)/(len(y)+1))
    return [{key:float(p[i]) for key,p in out.items()} for i in range(len(test))]


def summarize(rows):
    outcome={}
    for name,selected in (("all",rows),("no_prior_sharp",[r for r in rows if r["live"][-1]>.7*r["live"][0]]),
                          ("last8_nondeclining",[r for r in rows if r["live"][-1]>=r["live"][-3]])):
        if not selected:
            continue
        truth=[r["event"] for r in selected]
        metrics={k:event_metrics([r["p"][k] for r in selected],truth) for k in selected[0]["p"]}
        outcome[name]=dict(n=len(truth),events=int(sum(truth)),probabilities=metrics)
    return outcome


def bench(raw,bank,h):
    source=bank[str(h)]
    held={}
    for group in sorted({r["group"] for r in source}):
        donor=candidates(source,{"U2OS"} if group=="U2OS" else {"T98G","T98G_TMZ"},set())
        names={r["name"] for r in donor}
        test=[r.copy() for r in source if r["group"]==group and r["name"] in names]
        for bucket in range(10):
            matches=[r for r in test if fold(r["name"])==bucket]
            preds=classifications([r for r in donor if fold(r["name"])!=bucket],matches)
            for r,p in zip(matches,preds):
                r["p"]=p
        held[group]=summarize(test)
    target=harvard_rows(raw,h)
    lookup=aliases({r["name"] for r in source})
    train=candidates(source,set(),{match_name(name,lookup) for name in {r["name"] for r in target}})
    p=classifications(train,target)
    historical = {(r["group"],r["name"],r["dose"]):r for r in target}
    groups = sorted({r["group"] for r in target})
    peer_calibrations = {}
    for grp in groups:
        donors = [g for g in groups if g != grp]
        for drug in sorted({r["name"] for r in target}):
            other_pairs = [r for r in target if r["group"] in donors and r["name"] != drug]
            matched = [(r, historical.get((next(g for g in donors if g != r["group"]), r["name"], r["dose"])))
                       for r in other_pairs]
            matched = [(r, peer) for r, peer in matched if peer is not None]
            current = [r for r in target if r["name"] == drug and r["group"] == grp]
            reference = [[np.mean([historical[g,drug,r["dose"]]["change"] for g in donors])] for r in current]
            calibrated = calibrated_logit([[peer["change"]] for r,peer in matched],
                                           [r["event"] for r,peer in matched],reference)
            for r,probability in zip(current,calibrated):
                peer_calibrations[grp,drug,r["dose"]] = probability
    for r,estimates in zip(target,p):
        same=[s for s in target if s["group"]!=r["group"] and s["name"]==r["name"] and s["dose"]==r["dose"]]
        other=sorted((s for s in target if s["group"]==r["group"] and s["name"]==r["name"] and s["dose"]!=r["dose"]),
                     key=lambda s:s["dose"])
        doses=np.log([s["dose"] for s in other])
        dose=np.log(r["dose"])
        pp=(sum(s["event"] for s in same)+.5)/(len(same)+1)
        estimates["peer"]=pp
        estimates["peer_unsmoothed"]=float(np.mean([s["event"] for s in same]))
        estimates["peer_continuous"]=float(expit(-5*(np.mean([s["change"] for s in same])-np.log2(.7))))
        estimates["peer_calibrated_other_drugs"]=float(peer_calibrations[r["group"],r["name"],r["dose"]])
        estimates["half_peer_slopes"]=.5*(pp+estimates["three_slopes"])
        estimates["other_dose"]=float(np.interp(dose,doses,[s["event"] for s in other]))
        r["other_dose_change"]=float(np.interp(dose,doses,[s["change"] for s in other]))
        r["p"]=estimates
    errors=defaultdict(list)
    for r in target:
        errors[r["name"]].append((r["p"]["shape_neighbors"]-r["event"])**2 - (r["p"]["three_slopes"]-r["event"])**2)
    rng=np.random.default_rng(99)
    sampled=rng.choice([np.mean(v) for v in errors.values()],(2000,len(errors))).mean(axis=1)
    measures=dict(compound_bootstrap_neighbors_minus_slopes_brier=np.quantile(sampled,[.025,.975]).tolist(),
                  other_dose_count_mae=float(np.mean([abs(r["change"]-r["other_dose_change"]) for r in target])))
    return dict(held_background=held,harvard=summarize(target),harvard_details=measures,harvard_rows=target)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","bank","scores"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    bank=load(a.bank)["landmarks"]
    panels=live_screens(a.raw)
    for h in (44,52):
        bank[str(h)]=stanford_rows(panels,h)
    save(a.scores,{"landmarks":{h:bench(a.raw,bank,int(h)) for h in sorted(bank)}})
