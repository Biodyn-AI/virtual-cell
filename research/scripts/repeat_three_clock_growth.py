"""Fit three-clock kinetics and matched generic controls on disjoint historical laboratories."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repeat_dense_growth_fit import save_parts
from repeat_native_growth_history import CLOCKS, denoised, features

SETTINGS = tuple(itertools.product((.06, .24, .60), (0., .5, 1.), (0., .5, 1.)))


def design(counts, dates, lines):
    x = features(counts, dates, lines)
    logged = np.log2(np.asarray(counts) + 1)
    rates = np.diff(logged, axis=1)
    dates, lines = np.asarray(dates), np.asarray(lines)
    component = np.zeros((len(x), 2))
    for date, line in dict.fromkeys(zip(dates, lines, strict=True)):
        members = (dates == date) & (lines == line)
        centered = logged[members] - np.median(logged[members], axis=0)
        previous, current = centered[:, :-1], centered[:, 1:]
        # Identity retention is the prior when little relative-density variation exists.
        retention = np.clip((np.sum(previous * current) + 4) / (np.sum(previous**2) + 4), 0, 1)
        component[members, 0] = (retention - 1) * centered[:, -1]
        first, recent = rates[members].T
        slope = np.clip(np.sum(first * (recent - first)) / (np.sum(first**2) + 4), -1, 0)
        component[members, 1] = slope * recent
    return np.column_stack((x, component))


def kinetic(x, tau, pooling, density, reliable=True):
    own = tau**2 / (tau**2 + x[:, 5]) if reliable else np.ones(len(x))
    peer = (x[:, 3] + x[:, 4]) / 2
    alternative = (1 - 2*pooling/3) * x[:, 2] + (2*pooling/3) * peer
    return own*x[:, 0] + (1-own)*alternative + density*(x[:, 12]+x[:, 13])


def kname(tau, pooling, density):
    return f"kinetic/noise_{tau:g}_pool_{pooling:g}_density_{density:g}"


def rates(x):
    first, recent, average = x[:, 1], x[:, 0], x[:, 2]
    n0, n12, n24 = np.exp2(x[:, [8, 9, 6]]).T - 1
    def from_count(forecast):
        return np.log2((np.maximum(forecast, 0) + 1) / (n24 + 1))
    # A decreasing ratio of two positive log growth rates estimates Gompertz relaxation.
    attenuation = np.divide(recent, first, out=np.ones_like(recent), where=np.abs(first) > 1e-8)
    gompertz = recent*np.clip(attenuation, 0, 1)
    # A logistic trajectory is linear in inverse number after subtracting 1/K.
    inverse = 1/(np.column_stack((n0, n12, n24))+1)
    d0, d1 = np.diff(inverse, axis=1).T
    decay = np.divide(d1, d0, out=np.ones_like(d0), where=np.abs(d0) > 1e-10)
    fitted = np.maximum(1/(1+np.maximum(4*n24, 4)), inverse[:, 2] + np.clip(decay, 0, 1)*d1)
    return {"standard/hold":np.zeros(len(x)), "standard/log_recent":recent,
            "standard/log_average":average, "standard/log_damped":.5*(average+recent),
            "standard/log_acceleration":np.clip(2*recent-first, -4, 4),
            "standard/count_recent":from_count(2*n24-n12), "standard/count_average":from_count(n24+(n24-n0)/2),
            "standard/fixed_gompertz":.75*recent, "standard/fitted_gompertz":gompertz,
            "standard/fitted_logistic":from_count(1/fitted-1),
            "standard/fixed_logistic":from_count(n24 + (n24-n12)*.75),
            "standard/date_line_peer":x[:,3], "standard/line_peer":x[:,4],
            "historical/f30_count_noise":denoised(x,.24)}


def kinetic_bank(x):
    return {kname(*s):kinetic(x,*s) for s in SETTINGS}


def generic(train, target, query):
    out = {}
    for mode in ("direct", "residual"):
        baseline = train[:, 2] if mode=="residual" else 0
        query_prior = query[:, 2] if mode=="residual" else 0
        procedures = {f"ridge_{a:g}":make_pipeline(StandardScaler(), Ridge(alpha=a)) for a in (.1, 10, 100)}
        procedures.update({f"neighbor_{k}":make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=min(len(train),k))) for k in (5,15,45)})
        procedures["extra_trees"] = ExtraTreesRegressor(n_estimators=56,min_samples_leaf=4,random_state=361236,n_jobs=1)
        procedures["hist_gradient"] = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=8,l2_regularization=1,random_state=361236)
        for name, predictor in procedures.items():
            predictor.fit(train, target-baseline)
            out[f"generic/{name}/{mode}"]=predictor.predict(query)+query_prior
    return out


def date_weights(sites, dates):
    sites, dates = np.asarray(sites), np.asarray(dates)
    weights = np.zeros(len(sites))
    unique = np.unique(sites)
    for site in unique:
        group = sites==site
        clocks=np.unique(dates[group])
        for day in clocks:
            physical=group & (dates==day)
            weights[physical]=1/(len(unique)*len(clocks)*physical.sum())
    return weights


def select_blend(choices, generic_forecasts, y, weights):
    if not choices or not generic_forecasts:
        raise ValueError("Both method families require forecasts")
    rival_names=list(generic_forecasts)
    rival=np.array([generic_forecasts[k] for k in rival_names])
    # Vectorization preserves all ties and iteration order of the transparent finite grid.
    best=None
    for name,pred in choices.items():
        for fraction in (1.,.75,.5,.25):
            matrix=fraction*pred+(1-fraction)*rival
            scores=np.abs(matrix-y) @ weights
            pos=int(np.argmin(scores))
            candidate={"kinetic":name,"generic":rival_names[pos],"weight":fraction,"mae":float(scores[pos])}
            if best is None or candidate["mae"]<best["mae"]-1e-12 or (abs(candidate["mae"]-best["mae"])<=1e-12 and fraction>best["weight"]):
                best=candidate
    return best


def blended(choice, left, right):
    w=choice["weight"]
    return w*left[choice["kinetic"]] + (1-w)*right[choice["generic"]]


def history(previous, raw_source):
    old=pd.read_csv(previous/"matched_history/observed.csv.gz")
    early=pd.read_csv(previous/"early_wells.csv")
    late=pd.read_csv(raw_source/"late_counts.csv")
    keys=["site","acquisition","line","physical_group","condition","role"]
    new=early.merge(late.loc[late.hour.eq(36),[*keys,"count"]],on=keys,validate="one_to_one")
    if len(new)!=len(early):
        raise ValueError("Incomplete historical Seattle/Leiden source")
    new=new.rename(columns={"acquisition":"plate","count":"count36","condition":"drug"})
    new["study"]=new.site
    merged=pd.concat([old,new[old.columns]],ignore_index=True)
    if merged.group_id.duplicated().any() or merged.study.isin(["Berlin","Munich","ChapelHill"]).any():
        raise ValueError("Repeated history or current test data in historical training")
    dates=merged.plate.astype(str)
    day=dates.str.extract(r"((?:19|20)\d{6})(?:\D|$)",expand=False)
    merged["date"]=day.fillna(dates)
    return merged


def matrix(frame):
    x=np.empty((len(frame),14))
    for _, rows in frame.groupby("study",sort=False):
        x[rows.index]=design(rows[CLOCKS],rows.date,rows.line)
    return x


def crossfit(x,y,sites,allowed):
    output={}
    for s in np.unique(sites[allowed]):
        hold=(sites==s)&allowed
        train=(sites!=s)&allowed
        for key,pred in generic(x[train],y[train],x[hold]).items():
            if key not in output:
                output[key]=np.full(len(y),np.nan)
            output[key][hold]=pred
    return output


def subset(bank,mask):
    return {k:v[mask] for k,v in bank.items()}


def develop(stage, previous, raw_source):
    stage.mkdir(exist_ok=True,parents=True)
    h=history(previous,raw_source)
    h.to_csv(stage/"historical.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    x=matrix(h)
    y=np.log2((h.count36.to_numpy()+1)/(h.count24.to_numpy()+1))
    sites,dates=h.study.to_numpy(str),h.date.to_numpy(str)
    k=kinetic_bank(x)
    all_rows=np.ones(len(x),bool)
    g=crossfit(x,y,sites,all_rows)
    weights=date_weights(sites,dates)
    winner=select_blend(k,g,y,weights)
    other=select_blend(g,g,y,weights)
    # The outer site's observations are excluded even from every inner generic regression.
    nested={}
    for site in np.unique(sites):
        mask=sites!=site
        go=crossfit(x,y,sites,mask)
        w=date_weights(sites[mask],dates[mask])
        select=select_blend(subset(k,mask),subset(go,mask),y[mask],w)
        control=select_blend(subset(go,mask),subset(go,mask),y[mask],w)
        test=~mask
        wt=date_weights(sites[test],dates[test])
        nested[site]={"selected":select,"generic_choice":control,
                      "selected_mae":float(np.abs(blended(select,subset(k,test),subset(g,test))-y[test])@wt),
                      "generic_mae":float(np.abs(blended(control,subset(g,test),subset(g,test))-y[test])@wt)}
        print("validated historical institution",site,flush=True)
    scores={name:float(np.abs(out-y)@weights) for name,out in {**rates(x),**k,**g}.items()}
    report={"nominee":winner,"generic_blend":other,"historical_cases":h.study.value_counts().to_dict(),
            "component_scores":scores,"nested":nested,
            "nested_institution_averages":{a:float(np.mean([v[a] for v in nested.values()])) for a in ("selected_mae","generic_mae")}}
    (stage/"nomination.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(stage/"historical_arrays.npz",X=x,y=y,sites=sites,dates=dates,ids=h.group_id.to_numpy(str))
    save_parts(stage/"historical_oof.npz",h.group_id,{**k,**g})


def project(stage, receiving, name):
    query=pd.read_csv(receiving,dtype={"date":str})
    if query.group_id.duplicated().any() or query[CLOCKS].isna().any().any():
        raise ValueError("Incomplete or duplicated receiving observations")
    with np.load(stage/"historical_arrays.npz") as bank:
        x,y=bank["X"],bank["y"]
    q=design(query[CLOCKS],query.date,query.line)
    k,g=kinetic_bank(q),generic(x,y,q)
    choice=json.loads((stage/"nomination.json").read_text())
    nominee=choice["nominee"]
    variants={**rates(q),**k,**g,"project/selected":blended(nominee,k,g),"generic/selected_blend":blended(choice["generic_blend"],g,g)}
    setting=next(s for s in SETTINGS if kname(*s)==nominee["kinetic"])
    tau,pool,density=setting
    for key,base in {"no_density":kinetic(q,tau,pool,0),"no_pool":kinetic(q,tau,0,density),
                     "no_count_reliability":kinetic(q,tau,pool,density,False),
                     "kinetic_only":k[nominee["kinetic"]],"generic_only":g[nominee["generic"]]}.items():
        variants["ablation/"+key]=(nominee["weight"]*base+(1-nominee["weight"])*g[nominee["generic"]]
                                    if key not in ("kinetic_only","generic_only") else base)
    parts=stage/"parts"; parts.mkdir(exist_ok=True)
    features_dir=stage/"features"; features_dir.mkdir(exist_ok=True)
    save_parts(parts/(name+"_classical.npz"),query.group_id,variants)
    np.savez_compressed(features_dir/(name+"_matched.npz"),train_X=x,train_y=y,test_X=q,
                        train_prior=x[:,2],test_prior=q[:,2],source_row=query.group_id.to_numpy(str))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",type=Path); cli.add_argument("action",choices=("develop","project"))
    cli.add_argument("--previous",type=Path); cli.add_argument("--source",type=Path)
    cli.add_argument("--receiving",type=Path); cli.add_argument("--name")
    p=cli.parse_args()
    if p.action=="develop":
        develop(p.stage,p.previous,p.source)
    else:
        project(p.stage,p.receiving,p.name)
