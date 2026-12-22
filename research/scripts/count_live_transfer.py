"""Forecast the next day's viable cell counts from live-count histories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.spatial import cKDTree
from scipy.optimize import isotonic_regression

from death_benchmark_counts import SOURCE, aliases, checked, fold, match_name
from decline_balance_source import read_march
from lineage_clock import load, save

LANDMARKS = (36, 60)
VEHICLES = ("Control", "DMSO only", "TMZ only")
CUTOFFS = 2 ** -8, 2 ** 8


def history(time, live, vehicle, cutoff):
    """Interpolate within the available prefix only, relative to its last measured time."""
    time = np.asarray(time)
    prefix = time <= cutoff
    time = time[prefix]
    if not len(time) or time[0] > time[-1] - 24 or np.any(np.diff(time) <= 0):
        raise ValueError("Need ordered live and vehicle counts covering 24 h")
    sampled = []
    for series in (live, vehicle):
        values = np.asarray(series)[prefix]
        needed = time >= time[max(0, np.searchsorted(time, time[-1] - 24) - 1)]
        if not np.isfinite(values[needed]).all() or np.min(values[needed]) < 0:
            raise ValueError("Invalid measured count in prefix")
        sampled.append(np.interp(time[-1] + np.arange(-24, 1, 4), time, values))
    return time[-1], *sampled


def local_rules(live):
    l = np.log2(live + 1)
    early, late = 2 * (l[3]-l[0]), 2 * (l[-1]-l[3])
    methods = {"constant": 0., "damped_acceleration": late + .5 * (late - early)}
    for h in (8, 16, 24):
        idx = -1 - h // 4
        methods[f"local{h}"] = 24 / h * (l[-1] - l[idx])
        absolute = max(0.,live[-1] + (live[-1] - live[idx]) * 24 / h)
        methods[f"absolute{h}"] = np.log2((absolute + 1) / (live[-1] + 1))
    return methods


def features(row):
    l, v = np.log2(np.asarray(row["live"])+1), np.log2(np.asarray(row["vehicle"])+1)
    # Features are dimensionless rate summaries. Absolute object density is a
    # separate comparator because object counts depend on the microscope field.
    log_changes = l[-1] - l[:-1]
    relative = l - v
    segment = np.diff(l[::2])
    return np.r_[log_changes, l[-1]-l[3]-(l[3]-l[0]),
                 relative[-1]-relative[[0,3]], segment[-1]-segment[0], v[-1]-v[0]]


def old_features(row):
    l = np.log2(np.asarray(row["live"])+1)
    return np.r_[l[-1], l[-1]-np.log2(row["initial"]+1), (l[-1]-l[:-1])/np.arange(24,0,-4)]


def candidates(rows, excluded_backgrounds, excluded_names):
    return [r for r in rows if r["group"] not in excluded_backgrounds and r["name"] not in excluded_names]


def neighbors(x, y, xx, event):
    center = np.median(x,axis=0)
    spread = np.maximum(np.std(x,axis=0), .001)
    z = np.clip((x-center)/spread,-6,6)
    zt = np.clip((xx-center)/spread,-6,6)
    _, indices = cKDTree(z).query(zt,k=min(48,len(z)))
    indices = indices.reshape(len(zt),-1)
    return np.median(y[indices],axis=1), (event[indices].sum(axis=1)+.5)/(indices.shape[1]+1)


def legacy_live(train, targets, y):
    x, xx = [np.array([old_features(r) for r in rows]) for rows in (train,targets)]
    mu, sd = x.mean(0), np.maximum(x.std(0),1e-6)
    x, xx = np.clip((x-mu)/sd,-5,5), np.clip((xx-mu)/sd,-5,5)
    b = np.linalg.solve(x.T @ x + 24*np.eye(x.shape[1]),x.T @ (y-y.mean()))
    dist, ix = cKDTree(x).query(xx,k=min(48,len(x)))
    weight = 1 / (.1 + dist)
    return .5*(xx @ b + y.mean() + np.sum(weight*y[ix],axis=1)/weight.sum(axis=1))


def projections(train, targets):
    y = np.array([r["change"] for r in train])
    e = np.array([r["event"] for r in train],bool)
    x, xx = [np.array([features(r) for r in rows]) for rows in (train,targets)]
    estimates, prob = neighbors(x,y,xx,e)
    old = legacy_live(train,targets,y)
    per = []
    for i,r in enumerate(targets):
        live = np.array(r["live"])
        local = local_rules(live)
        per.append({"count":dict(local, shape=estimates[i], legacy_live=old[i],
                                 shape_plus_trend=.5*(estimates[i]+local["local16"])),
                    "prob":{"neighbors":prob[i],"donor_prevalence":(e.sum()+.5)/(len(e)+1),
                            "recent_decline":float(live[-1]<=.7*live[0])}})
    return per


def live_screens(raw):
    panels = {}
    for arm, spec in SOURCE.items():
        book = load_workbook(checked(raw,spec),read_only=True,data_only=True)
        try:
            rows=iter(book["Pass QC"].values)
            head=next(r for r in rows if r[0] in ("Compound","Compound Name"))
            starts=[i for i,v in enumerate(head) if v=="phenotypic_Marker"]
            left,right=starts
            clocks=np.array(head[left+1:right])
            if list(clocks)!=list(head[right+1:right+1+len(clocks)]):
                raise ValueError("Unexpected Stanford count clocks")
            names, controls = {}, []
            for row in rows:
                if row[right]!="mKate2+":
                    continue
                name=str(row[0]).strip()
                # Only the nuclear live channel is converted into numbers.
                trace=np.array([float(v) if isinstance(v,(int,float)) else np.nan
                                for v in row[right+1:right+len(clocks)+1]])
                if name in VEHICLES:
                    controls.append(trace)
                elif name in names:
                    raise ValueError(f"Duplicate live trajectory for {name}")
                elif np.isfinite(trace[0]) and trace[0]>0:
                    names[name]=trace
            panels[arm]=clocks,names,np.nanmedian(controls,axis=0)
        finally:
            book.close()
    return panels


def record(group,name,dose,live,vehicle,initial,actual):
    start=float(live[-1])
    if start<=0 or actual < 0 or not np.isfinite(actual):
        raise ValueError("Expected positive origin and finite observed endpoint")
    return dict(group=group,name=name,dose=dose,live=live.tolist(),vehicle=vehicle.tolist(),
                initial=float(initial),end=float(actual),change=float(np.log2((actual+1)/(start+1))),
                event=bool(actual<=.7*start))


def stanford_rows(panels,clock):
    rows=[]
    for arm,(times,curves,ctrl) in panels.items():
        for name,curve in sorted(curves.items()):
            try:
                _,live,vehicle=history(times,curve,ctrl,clock)
                end=curve[np.flatnonzero(times==clock+24)[0]]
                rows.append(record(arm,name,5.,live,vehicle,curve[0],end))
            except ValueError:
                continue
    return rows


def harvard_rows(raw,clock):
    rows=[]
    for acc in (1408,1409,1410):
        for (name,dose),plates in read_march(raw,acc).items():
            starts,vehicles,initial,ends=[],[],[],[]
            for _,time,values in plates:
                t0,live,ctrl=history(time,values[:,0],values[:,1],clock)
                if t0+24>time[-1]:
                    raise ValueError("Unsupported Harvard follow-up window")
                starts.append(live);vehicles.append(ctrl);initial.append(values[0,0])
                ends.append(np.interp(t0+24,time,values[:,0]))
            rows.append(record(str(acc+18901),name,dose,np.mean(starts,0),np.mean(vehicles,0),
                               np.mean(initial),np.mean(ends)))
    return rows


def event_metrics(probs, events):
    probs,events=np.asarray(probs),np.asarray(events,bool)
    flagged=probs>=.5
    true=flagged & events
    # Tied probabilities have the same precision/recall threshold.
    order=np.argsort(-probs,kind="stable")
    ends=np.r_[np.flatnonzero(np.diff(probs[order])!=0),len(probs)-1]
    positives=np.cumsum(events[order])[ends]
    average_precision=np.sum(np.diff(np.r_[0,positives]) * positives/(ends+1))/max(1,events.sum())
    return dict(brier=float(np.mean((probs-events)**2)),average_precision=float(average_precision),
                precision=float(true.sum()/max(1,flagged.sum())),recall=float(true.sum()/max(1,events.sum())),
                flagged=int(flagged.sum()))


def summarize(rows):
    events = np.array([r["event"] for r in rows])
    output = dict(n=len(rows), events=int(sum(events)), counts={}, probabilities={})
    for method in rows[0]["pred"]["count"]:
        starts=np.array([r["live"][-1] for r in rows])
        preds=np.array([r["pred"]["count"][method] for r in rows])
        # All outputs share a nonnegative lower bound, including empirical slopes.
        forecasts=np.maximum(0.,(starts+1)*np.exp2(np.clip(preds,-8,8))-1)
        observed=np.array([r["end"] for r in rows])
        errors=abs(np.log2((forecasts+1)/(observed+1)))
        output["counts"][method]=dict(mae=float(errors.mean()),
            sharp_mae=float(errors[events].mean()) if events.any() else None,
            predicted_sharp=int(np.sum(forecasts<=.7*starts)),sharp_recalled=int(np.sum(events & (forecasts<=.7*starts))))
    for key in rows[0]["pred"]["prob"]:
        output["probabilities"][key]=event_metrics([r["pred"]["prob"][key] for r in rows], events)
    return output


def background_results(rows):
    scores={}
    for group in sorted({r["group"] for r in rows}):
        arms = {"U2OS"} if group=="U2OS" else {"T98G","T98G_TMZ"}
        donor = candidates(rows,arms,set())
        target = [r.copy() for r in rows if r["group"]==group]
        matches=defaultdict(list)
        for r in donor:
            matches[r["name"]].append(r)
        # Equal sample for the strongest empirical comparator and all fitted models.
        target=[r for r in target if r["name"] in matches]
        for bucket in range(10):
            test=[r for r in target if fold(r["name"])==bucket]
            train=[r for r in donor if fold(r["name"])!=bucket]
            for r,pred in zip(test,projections(train,test)):
                peer=matches[r["name"]]
                shift=np.mean([v["change"] for v in peer])
                prior=np.mean([local_rules(np.array(v["live"]))["local24"] for v in peer])
                pred["count"].update(same_compound=shift, matched_shape=.5*(pred["count"]["shape"]+shift),
                                     matched_legacy=.5*(pred["count"]["legacy_live"]+shift),
                                     adapted_peer=shift+.5*(pred["count"]["local24"]-prior))
                p=(sum(v["event"] for v in peer)+.5)/(len(peer)+1)
                pred["prob"].update(same_compound=p,matched_shape=.5*(p+pred["prob"]["neighbors"]))
                r["pred"]=pred
        scores[group]=summarize(target)
    return scores


def harvard_predictions(bank,rows):
    output=[]
    labels=aliases({r["name"] for r in bank})
    excluded={match_name(n,labels) for n in {r["name"] for r in rows}}
    train=candidates(bank,set(),excluded)
    for grp in sorted({r["group"] for r in rows}):
        target=[r for r in rows if r["group"]==grp]
        donors=[r for r in rows if r["group"]!=grp]
        curves=defaultdict(dict)
        for r in donors:
            curves[r["group"],r["name"]][r["dose"]]=r
        monotone={}
        for k,curve in curves.items():
            doses=sorted(curve)
            fitted=isotonic_regression([curve[d]["change"] for d in doses],increasing=False).x
            monotone[k]=dict(zip(doses,fitted))
        reference=projections(train,target)
        for drug in sorted({r["name"] for r in target}):
            subset=[i for i,r in enumerate(target) if r["name"]==drug]
            localbank=[r for r in donors if r["name"]!=drug]
            lp=projections(localbank,[target[i] for i in subset])
            for i,local in zip(subset,lp):
                r=target[i]
                shape=reference[i]
                dose=r["dose"]
                peer=[curve[dose] for (_,n),curve in curves.items() if n==drug and dose in curve]
                shift=np.mean([p["change"] for p in peer])
                trend=np.mean([2*np.log2((p["live"][-1]+1)/(p["live"][3]+1)) for p in peer])
                target_trend=2*np.log2((r["live"][-1]+1)/(r["live"][3]+1))
                iso=np.mean([curve[dose] for (_,n),curve in monotone.items() if n==drug and dose in curve])
                p=(sum(p["event"] for p in peer)+.5)/(len(peer)+1)
                shape["count"].update(same_dose=shift,monotone_dose=iso,other_drug_shape=local["count"]["shape"],
                                      peer_acceleration=shift+target_trend-trend,
                                      half_peer_acceleration=shift+.5*(target_trend-trend),
                                      half_monotone_shape=.5*(iso+shape["count"]["shape"]),
                                      half_monotone_trend=.5*(iso+shape["count"]["local16"]))
                shape["prob"].update(peer=p,other_drug_shape=local["prob"]["neighbors"],
                                     half_peer_shape=.5*(p+shape["prob"]["neighbors"]))
                output.append(dict(**r,pred=shape))
    return output


def harvard_report(rows):
    overall=summarize(rows)
    by_group={g:summarize([r for r in rows if r["group"]==g]) for g in sorted({r["group"] for r in rows})}
    by_drug={g:summarize([r for r in rows if r["name"]==g]) for g in sorted({r["name"] for r in rows})}
    differences=np.array([z["counts"]["monotone_dose"]["mae"]-z["counts"]["half_peer_acceleration"]["mae"]
                          for z in by_drug.values()])
    rng=np.random.default_rng(914)
    overall["paired_drug_bootstrap_monotone_minus_half_acceleration"]=np.quantile(
        rng.choice(differences,(2000,len(differences))).mean(axis=1),[.025,.975]).tolist()
    return dict(all=overall,by_recording=by_group,by_drug=by_drug,rows=rows)


def run(raw, bank, outcome):
    panels=live_screens(raw)
    source={str(h):stanford_rows(panels,h) for h in LANDMARKS}
    save(bank,{"landmarks":source,"source_sha256":{k:v[1] for k,v in SOURCE.items()}})
    report={}
    for h in LANDMARKS:
        train=source[str(h)]
        rows=harvard_rows(raw,h)
        report[str(h)]=dict(held_background=background_results(train),
                            external_harvard=harvard_report(harvard_predictions(train,rows)))
    from count_live_transfer_sparse import sparse_score
    save(outcome,dict(landmarks=report,umass=sparse_score(raw,panels)))


def predict_public(bank, hour, name, live, vehicle, initial):
    from count_live_transfer_challenge import classifications
    rows=bank["landmarks"][str(hour)]
    match=match_name(name,aliases({r["name"] for r in rows}))
    donor=candidates(rows,set(),{match})
    if len(live)!=7 or len(vehicle)!=7 or not np.isfinite([*live,*vehicle,initial]).all() or min(*live,*vehicle,initial)<0 or live[-1]<=0:
        raise ValueError("Provide seven nonnegative finite counts per channel, a positive origin and a valid initial count")
    target=dict(live=live,vehicle=vehicle,initial=initial)
    proposed=projections(donor,[target])[0]
    calibrated=classifications(donor,[target])[0]
    return dict(future_counts={m:max(0.,float((live[-1]+1)*2**np.clip(v,-8,8)-1)) for m,v in proposed["count"].items()},
                sharp_loss_probabilities=dict(proposed["prob"],**calibrated),excluded_donor_name=match)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest="mode",required=True)
    build=stages.add_parser("run")
    for name in ("raw","bank","outcome"):
        build.add_argument(name,type=Path)
    call=stages.add_parser("predict")
    call.add_argument("bank",type=Path)
    call.add_argument("--drug",required=True)
    call.add_argument("--hour",choices=LANDMARKS,required=True,type=int)
    call.add_argument("--live",nargs=7,type=float,required=True)
    call.add_argument("--vehicle",nargs=7,type=float,required=True)
    call.add_argument("--initial",type=float,required=True)
    a=cli.parse_args()
    if a.mode=="run":
        run(a.raw,a.bank,a.outcome)
    else:
        print(json.dumps(predict_public(load(a.bank),a.hour,a.drug,a.live,a.vehicle,a.initial),sort_keys=True))
