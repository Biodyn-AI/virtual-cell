"""Compare independent daughters at exactly the same age, treatment, and forecast time."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from lineage_clock import load,save
from rb_cdk2_cross_lab import ARMS,CLOCKS,SHEETS,SOURCE_SHA,digest,interpolate,receiver_signals


def concordance(rows,y,prediction):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[(r["hour"],r["age"])].append(i)
    pairs,n,correct=0,0,0.
    y=np.asarray(y,bool);prediction=np.asarray(prediction)
    for indices in groups.values():
        actual=y[indices]
        pos=int(sum(actual));both=pos*(len(indices)-pos)
        if not both: continue
        correct+=rankdata(prediction[indices])[actual].sum()-pos*(pos+1)/2
        pairs+=both
        n+=1
    return {"pairs":pairs,"groups":n,"auc":float(correct/pairs) if pairs else None}


def paired_interval(rows,loss_difference):
    # Resample daughters within the arm, keeping all decisions of a daughter
    # together. Each replicate gives equal weight to the four forecast times.
    ids,inverse=np.unique([r["id"] for r in rows],return_inverse=True)
    sums=np.zeros((len(ids),len(CLOCKS)));counts=np.zeros_like(sums)
    hours=np.array([CLOCKS.index(r["hour"]) for r in rows])
    np.add.at(sums,(inverse,hours),loss_difference)
    np.add.at(counts,(inverse,hours),1.)
    rng=np.random.default_rng(16766)
    gain=[]
    for _ in range(20):
        pick=rng.integers(0,len(ids),(50,len(ids)))
        gain.extend((sums[pick].sum(1)/counts[pick].sum(1)).mean(1))
    return np.quantile(gain,[.025,.975]).tolist()


def run(source,fit,table):
    from openpyxl import load_workbook
    if digest(source)!=SOURCE_SHA or table["source_sha256"]!=SOURCE_SHA:
        raise ValueError("Mismatched observation source")
    book=load_workbook(source,read_only=True,data_only=True)
    answer={}
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            cohort=table["observations"][arm]
            readings=receiver_signals(book,arm,sheet,cohort)
            rows=[r for r,v in zip(cohort,readings) if v is not None]
            cdk2=np.array([v for v in readings if v is not None])
            age=np.array([r["age"] for r in rows]);y=np.array([r["event"] for r in rows],bool)
            pred=interpolate(age,cdk2,fit["coefficients"])
            change=(pred["age"]-y)**2-(pred["age_interaction"]-y)**2
            by_hour={}
            for h in CLOCKS:
                mask=np.array([r["hour"]==h for r in rows])
                visits=[r for r,keep in zip(rows,mask) if keep]
                by_hour[str(h)]={"decisions":len(visits),"events":int(y[mask].sum()),
                                 "same_age_auc":concordance(visits,y[mask],pred["age_interaction"][mask]),
                                 "observed_fraction":float(y[mask].mean()),"mean_age_forecast":float(pred["age"][mask].mean()),
                                 "mean_reporter_forecast":float(pred["age_interaction"][mask].mean()),
                                 "brier_gain":float(change[mask].mean())}
            answer[arm]={"by_hour":by_hour,"same_age_time":{k:concordance(rows,y,p) for k,p in pred.items()},
                         "paired_daughter_brier_gain_95":paired_interval(rows,change),
                         "clocks_improving_brier":sum(float(change[[r["hour"]==h for r in rows]].mean())>0 for h in CLOCKS)}
    finally:
        book.close()
    return answer


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("workbook","fit","observations","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    save(a.output,run(a.workbook,load(a.fit),load(a.observations)))
