"""Score frozen growth forecasters on independent, completely held laboratories."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from competitive_counts import (analytical, anchor, forecast_model, howard, lower_bound,
                                model_matrix, sample, upstream_dip)
from count_live_transfer import features as old_shape_features, neighbors as old_neighbors
from count_warning import drug_keys
from lineage_clock import load, save


def completed(rows):
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        groups[r["screen"],r["line"],r["plate"],r["clock"],r["horizon"],r["drug"]][r["dose"]].append(r)
    output=[]
    for r in rows:
        panel=groups[r["screen"],r["line"],r["plate"],r["clock"],r["horizon"],r["drug"]]
        peers=[v["y"] for v in panel[r["dose"]] if v["well"]!=r["well"]]
        other=sorted((d,np.median([v["y"] for v in members])) for d,members in panel.items() if d!=r["dose"])
        refs={}
        if peers:
            refs["complete_replicate"]=float(np.median(peers))
        if other:
            doses,values=zip(*other)
            refs["complete_neighbor"]=float(np.interp(np.log(r["dose"]),np.log(doses),values))
        output.append(refs)
    return output


def old_project(raw,rows,path):
    bank=load(path)["landmarks"]
    curves=howard(raw)
    by_line=defaultdict(list)
    for k,pair in curves.items():
        if k[3]==0:
            by_line[k[1]].append(pair)
    for clock in (36,60):
        panel=[r for r in rows if r["screen"]=="Texas" and r["clock"]==clock and r["horizon"]==24]
        donors=[v for v in bank[str(clock)] if not drug_keys(v["name"]) & drug_keys("Doxorubicin")]
        matrix=np.array([old_shape_features(v) for v in donors])
        targets,matched=[],[]
        for r in panel:
            key=r["plate"],r["line"],r["drug"],r["dose"],r["well"]
            t,y=curves[key]
            times=r["origin"]+np.arange(-24,1,4)
            live=np.interp(times,t[t<=r["origin"]],y[t<=r["origin"]])
            ct=[]
            for tt,yy in by_line[r["line"]]:
                avail=(tt>=0)&(tt<=r["origin"])&np.isfinite(yy)
                if avail.any() and tt[avail][0]<=times[0] and tt[avail][-1]>=times[-1] and min(yy[avail])>=0:
                    ct.append(np.interp(times,tt[avail],yy[avail]))
            if ct:
                targets.append(old_shape_features(dict(live=live,vehicle=np.median(ct,axis=0))))
                matched.append(r)
        if matched:
            pred,_=old_neighbors(matrix,np.array([v["change"] for v in donors]),np.array(targets),
                                  np.array([v["event"] for v in donors]))
            for r,p in zip(matched,pred):
                r["old_shape"]=float(p)
                r["old_shape_plus_trend"]=(float(p)+r["r16"])/2


def methods(bank,rows):
    h=rows[0]["horizon"]
    predictions=analytical(rows,h)
    x=model_matrix(rows); base=anchor(rows,h)
    for k,model in bank["models"].items():
        predictions[k]=forecast_model(model,x,base)
    predictions["chosen"]=predictions[bank["selected"]]
    predictions["selected_window"]=predictions[bank["selected_window"]]
    return {k:lower_bound(rows,p) for k,p in predictions.items()}


def stats(rows,pred,reference="chosen"):
    y=np.array([r["y"] for r in rows])
    errors={k:np.array(v)-y for k,v in pred.items()}
    performance={k:dict(mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e*e))),
                        bias=float(np.mean(e)),count_factor=float(2**np.mean(abs(e))))
                 for k,e in errors.items()}
    # Preserve the entire series for each physical well under block resampling.
    def compare(group):
        identities=[tuple(r[k] for k in group) for r in rows]
        groups,indices=np.unique(np.array(["|".join(map(str,k)) for k in identities]),return_inverse=True)
        counts=np.bincount(indices)
        if len(counts)<2:
            return dict(n=len(counts))
        rng=np.random.default_rng(4728)
        draws=rng.integers(len(counts),size=(1200,len(counts)))
        diff={}
        for k,e in errors.items():
            if k==reference:continue
            totals=np.bincount(indices,weights=abs(errors[reference])-abs(e))
            dist=totals[draws].sum(axis=1)/counts[draws].sum(axis=1)
            diff[k]=np.percentile(dist,[2.5,97.5]).tolist()
        return dict(n=len(counts),mae_difference_95=diff)
    blocks={"date_ci":compare(("day",))} if "day" in rows[0] else {}
    return dict(**blocks,n=len(rows), wells=len({(r["plate"],r["well"]) for r in rows}),
                metrics=performance,plate_ci=compare(("plate",)),condition_ci=compare(("plate","drug","dose")))


def report(rows,bank):
    pred=methods(bank,rows)
    summary=stats(rows,pred)
    # Complete endpoints from other wells are comparators with additional information.
    for k in ("complete_replicate","complete_neighbor","old_shape","old_shape_plus_trend"):
        ids=[i for i,r in enumerate(rows) if k in r]
        if ids:
            sub=[rows[i] for i in ids]
            summary[k]=stats(sub,dict({m:v[ids] for m,v in pred.items()},**{k:[r[k] for r in sub]}))
    return summary


def score(raw,bank_path,old_bank,output):
    frozen=load(bank_path)
    rows=sample(raw,("Texas","Gutu"),(36,60,84,108),upstream_dip(raw))
    for r,refs in zip(rows,completed(rows)):
        r.update(refs)
    old_project(raw,rows,old_bank)
    scores={}
    for screen in ("Texas","Gutu"):
        scores[screen]={}
        for h in (24,48):
            test=[r for r in rows if r["screen"]==screen and r["horizon"]==h]
            cohorts={"primary":[r for r in test if r["clock"] in (36,60)],
                     "late":[r for r in test if r["clock"] in (84,108)]}
            for clock in (36,60,84,108):
                cohorts[str(clock)]=[r for r in test if r["clock"]==clock]
            for line in sorted({r["line"] for r in test}):
                cohorts[line+"_primary"]=[r for r in cohorts["primary"] if r["line"]==line]
            scores[screen][str(h)]={name:report(group,frozen[str(h)]) for name,group in cohorts.items() if group}
            if test:
                p=methods(frozen[str(h)],test)
                for i,r in enumerate(test):
                    r["forecast"]={k:float(v[i]) for k,v in p.items()}
    save(output,dict(scores=scores,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","bank","old_bank","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args();score(a.raw,a.bank,a.old_bank,a.output)
