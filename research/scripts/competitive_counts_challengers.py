"""Compare direct regularized and boosted forecasts at the same receiving-plate information budget."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from competitive_counts import forecast_model, portable_tree
from competitive_counts_score import stats
from competitive_counts_washout import DATES, ORIGINAL, design, make_rows
from lineage_clock import load, save


def predict_direct(model,rows):
    return forecast_model(model,design(rows,True),np.zeros(len(rows)))


def fit_direct(rows,kind,config):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    x=design(rows,True)
    y=np.array([r["y"] for r in rows])
    counts=Counter(r["line"] for r in rows)
    w=np.array([1/counts[r["line"]] for r in rows]);w*=len(w)/sum(w)
    if kind=="ridge":
        center=np.average(x,axis=0,weights=w)
        scale=np.maximum(.001,np.sqrt(np.average((x-center)**2,axis=0,weights=w)))
        z=np.clip((x-center)/scale,-8,8)
        fit=Ridge(alpha=(.1,1.,10.,100.)[config]).fit(z,y,sample_weight=w)
        model=dict(kind=kind,center=center.tolist(),scale=scale.tolist(),coef=fit.coef_.tolist(),
                   intercept=float(fit.intercept_))
    else:
        z=x
        fit=HistGradientBoostingRegressor(loss="absolute_error",learning_rate=.08,max_iter=90,
                max_leaf_nodes=(7,15)[config//2],min_samples_leaf=20,l2_regularization=(1.,10.)[config%2],
                early_stopping=False,random_state=412).fit(x,y,sample_weight=w)
        model=portable_tree(fit)
    model.update(weight=1.,residual=False,config=config)
    np.testing.assert_allclose(predict_direct(model,rows),fit.predict(z),atol=1e-10)
    return model


def freeze(raw,out):
    rows=make_rows(raw,"Texas_train")
    bank={}
    for h in (24,48):
        panel=[r for r in rows if r["horizon"]==h]
        methods={}
        for kind in ("ridge","tree"):
            cv=defaultdict(dict)
            for line in ORIGINAL:
                held=[r for r in panel if r["line"]==line];train=[r for r in panel if r["line"]!=line]
                y=np.array([r["y"] for r in held])
                for conf in range(4):
                    cv[conf][line]=float(np.mean(abs(predict_direct(fit_direct(train,kind,conf),held)-y)))
            conf=min(cv,key=lambda c:np.mean(list(cv[c].values())))
            methods[kind]=dict(model=fit_direct(panel,kind,conf),folds=cv)
        bank[str(h)]=methods
    save(out,bank)


def score(bankpath,heldpath,out):
    bank=load(bankpath); held=load(heldpath); summaries={}
    dates={acq:date.date().isoformat() for group in DATES.values() for acq,date in group}
    for lab,payload in held.items():
        for h in (24,48):
            rows=[dict(r) for r in payload["rows"] if r["horizon"]==h]
            for k,v in bank[str(h)].items():
                for r,p in zip(rows,predict_direct(v["model"],rows)):
                    r["p"][k]=float(p)
            for r in rows:
                if r["plate"] in dates:r["day"]=dates[r["plate"]]
            peers=defaultdict(list)
            for r in rows:
                peers[r["plate"],r["arm"],r["clock"]].append(r)
            for group in peers.values():
                for r in group:
                    endpoints=[v["y"] for v in group if v["well"]!=r["well"]]
                    if endpoints:r["complete_peers"]=float(np.median(endpoints))
            groups={"all":rows,
                    "36_60":[r for r in rows if r["clock"] in (36,60)]}
            for k in ("line","plate"):
                for key in sorted({r[k] for r in rows}):
                    groups[key]=[r for r in rows if r[k]==key]
            def summary(sub,comparators):
                pred={key:[r["p"][key] for r in sub] for key in sub[0]["p"]}
                pred.update({k:[r[k] for r in sub] for k in comparators})
                return stats(sub,pred)
            metrics={}
            for k,sub in groups.items():
                if not sub:continue
                report=summary(sub,[])
                for comp in ("historical","historical_plus_rate","complete_peers"):
                    matched=[r for r in sub if comp in r]
                    if matched:report[comp]=summary(matched,[comp])
                metrics[k]=report
            summaries[f"{lab}_{h}"]=metrics
    save(out,summaries)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("freeze")
    p.add_argument("raw",type=Path);p.add_argument("out",type=Path)
    p=sub.add_parser("score")
    p.add_argument("bank",type=Path);p.add_argument("held",type=Path);p.add_argument("out",type=Path)
    a=parser.parse_args()
    if a.mode=="freeze":freeze(a.raw,a.out)
    else:score(a.bank,a.held,a.out)
