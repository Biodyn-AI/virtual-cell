"""Use the released two-window CDK2 model in a held-well, six-hour population balance."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import rankdata

from daughter_reporter_history import SINGLE,eligible,fit,probabilities
from daughter_reporter_source import window_pair
from division_counts import AGES,ORIGINS,ledger,nuisance
from lineage_clock import load,save


def history_pair(raw,now):
    if now<19:return None,None
    recent=np.asarray(raw[now-19:now+1])
    with np.errstate(divide="ignore",invalid="ignore"):
        ratio=recent[:,12]/recent[:,10]
    return window_pair(ratio,ratio,19)


def prepare(raw,base):
    earlier=load(raw/"released_min_histories.json.gz")
    result={}
    for field,site in base["sites"].items():
        path=raw/(field+".mat")
        if sha256(path.read_bytes()).hexdigest()!=earlier["source_sha256"][path.name] or site["raw_sha256"]!=earlier["source_sha256"][path.name]:
            raise ValueError("History training records and source movie do not match")
        tracks=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=["cells"])["cells"]
        vis,birth,_,division,*_=ledger(tracks)
        # Check the prior release end-to-end from the original movie: enrollment, IDs,
        # both reporter windows, and confirmed outcome at every donor training age.
        supplied={(int(r["id"].rsplit("/",1)[1]),r["age"]):r for r in earlier["groups"][field]}
        if len(supplied)!=len(earlier["groups"][field]):raise ValueError("Duplicate donor landmark")
        checked=0
        for i in np.flatnonzero(birth>=0):
            for age in AGES:
                now=int(birth[i]+5*age)
                if now+30>=vis.shape[1] or not vis[i,now]:continue
                r=supplied.get((i+1,age))
                if r is None or history_pair(tracks[i].raw,now)!=(r["cdk2"],r["prior_cdk2"]) or bool(now<division[i]<=now+30)!=r["y"]:
                    raise ValueError("Released donor observation differs from native movie")
                checked+=1
        if checked!=len(supplied):raise ValueError("Donor enrollment differs from native movie")
        windows={}
        for hour,v in site["windows"].items():
            now=int(hour)*5;features=[];labels=[]
            for row,event in zip(v["features"],v["truth"]["labels"]):
                ident,age=row[:2]
                current,previous=history_pair(tracks[ident-1].raw,now)
                if current is None or previous is None:continue
                features.append(dict(id=ident,field=field,age=age,hour=0,active=False,cdk2=current,prior_cdk2=previous))
                labels.append(event)
            original=v["truth"]
            y={k:original[k] for k in ("splits","starts","ends","N_end","later")}
            y.update(eligible=sum(labels),other=original["other"]+original["eligible"]-sum(labels),labels=labels)
            later=(division>now)&(division<=now+30)&~vis[:,now]
            y["later_witnessed_newborn"]=int((later&(birth>now)).sum())
            y["later_without_known_birth"]=int((later&(birth<0)).sum())
            y["later_returning_known"]=int((later&(birth>=0)&(birth<=now)).sum())
            if y["later"]!=sum(y[k] for k in ("later_witnessed_newborn","later_without_known_birth","later_returning_known")):
                raise ValueError("Later split subclass totals disagree")
            windows[hour]={"features":features,"N":v["N"],"E":len(features),"previous":v["previous"],"truth":y}
        result[field]={"well":site["well"],"windows":windows,"audited_training_observations":checked}
    return {"sites":result,"released_donor_hash":sha256((raw/"released_min_histories.json.gz").read_bytes()).hexdigest()}


def get_predictions(receivers,model):
    # Whitelisting prevents both event and follow-up information from reaching the design.
    features=[{k:r[k] for k in ("age","hour","active","cdk2","prior_cdk2")} for r in receivers]
    return {m:p.tolist() for m,p in probabilities(features,model).items()} if features else {m:[] for m in SINGLE}


def fit_well(panel,training,base_forecast,held):
    groups=panel["sites"]
    donors=sorted(k for k,g in groups.items() if g["well"]!=held)
    if len(donors)!=6:raise ValueError("A donor physical well is missing")
    model=fit([r for k in donors for r in eligible(training[k],False)],SINGLE,False)
    predictions={}
    for h in map(str,ORIGINS):
        counts={k:{"well":groups[k]["well"],"N":groups[k]["windows"][h]["N"],"E":groups[k]["windows"][h]["E"],
                   **groups[k]["windows"][h]["truth"]} for k in donors}
        other,later,flow,emp=nuisance(counts,held)
        for field,g in groups.items():
            if g["well"]!=held:continue
            v=g["windows"][h];key=field+"|"+h
            prior=base_forecast[held]["predictions"][key]
            N,E=v["N"],v["E"]
            risk=get_predictions(v["features"],model)
            expected={m:float(np.sum(p)) for m,p in risk.items()}
            residual=(N-E)*other+N*(later+flow)
            preds={m:prior["pred"][m] for m in ("persistence","matched_peers","density_peers","recent_linear","recent_exp","WT_clock")}
            for m,e in expected.items():
                preds["coupled_"+m]=float(N+residual+e)
                preds["density_"+m]=float(prior["pred"]["density_peers"]+e-E*emp)
            preds["fraction_coupled"]=float(N+residual+E*emp)
            predictions[key]={"pred":preds,"risk":risk,"expected":expected,"ids":[r["id"] for r in v["features"]],
                              "residual":float(residual),"flow":float(N*flow),"empirical_eligible":float(E*emp)}
    return {"donors":donors,"fit":model,"predictions":predictions}


def freeze(panel,training,base_forecast):
    out={}
    for held in sorted({g["well"] for g in panel["sites"].values()}):
        # Make the held source training rows and joint-target labels structurally unavailable.
        # Re-evaluate from the ordinary tables and insist that omitting all held labels
        # from all windows and all cell ages produces the identical frozen forecasts.
        masked={"sites":{}}
        for field,g in panel["sites"].items():
            masked["sites"][field]=g if g["well"]!=held else {"well":held,"windows":{
                h:{k:x for k,x in v.items() if k!="truth"} for h,v in g["windows"].items()}}
        clean={k:v for k,v in training.items() if panel["sites"][k]["well"]!=held}
        safe=fit_well(masked,clean,base_forecast,held)
        if safe!=fit_well(panel,training,base_forecast,held):
            raise ValueError("Forecast changed when held source and target labels were removed")
        out[held]=safe
    return out


def score(panel,frozen):
    records={};bins=defaultdict(list);individual=defaultdict(list)
    for held,spec in frozen.items():
        for key,p in spec["predictions"].items():
            field,h=key.split("|");v=panel["sites"][field]["windows"][h];y=v["truth"]
            if [r["id"] for r in v["features"]]!=p["ids"]:raise ValueError("Cell identities disagree")
            pred={**p["pred"],"oracle_eligible":v["N"]+p["residual"]+y["eligible"],"oracle_all_splits":v["N"]+p["flow"]+y["splits"]}
            r={"E":v["E"],"N":v["N"],**{k:x for k,x in y.items() if k!="labels"},"pred":pred,
               "expected":{**p["expected"],"empirical":p["empirical_eligible"]}}
            records[key]=r;bins[held+"|"+h].append(r)
            if h!="46":
                for m,prob in p["risk"].items():individual[field,m].extend(zip(y["labels"],prob))
    wells={}
    for key,group in bins.items():
        if len(group)!=2:raise ValueError("Missing physical well site")
        r={k:sum(v[k] for v in group) for k in group[0] if k not in ("pred","expected")}
        for k in ("pred","expected"):r[k]={m:sum(v[k][m] for v in group) for m in group[0][k]}
        wells[key]=r
    def scores(group,late):
        q=[v for k,v in group.items() if (k.split("|")[1]=="46")==late]
        return {m:{"MAE":float(np.mean([abs(v["pred"][m]-v["N_end"]) for v in q])),
                   "log2_MAE":float(np.mean([abs(np.log2((v["pred"][m]+.5)/(v["N_end"]+.5))) for v in q]))}
                for m in q[0]["pred"]}
    indiv={}
    for m in SINGLE:
        b=[];auc=[]
        for (field,name),pairs in individual.items():
            if name!=m:continue
            y,p=np.array(pairs).T;y=y.astype(bool);n=y.sum()
            b.append(np.mean((p-y)**2));auc.append((rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
        indiv[m]={"site_mean_Brier":float(np.mean(b)),"site_mean_AUC":float(np.mean(auc))}
    primary=[r for k,r in wells.items() if not k.endswith("|46")]
    return {"sites":records,"wells":wells,"primary":scores(wells,False),"primary_sites":scores(records,False),
            "sensitivity46":scores(wells,True),"single":indiv,"eligible_count_mae":{
                m:float(np.mean([abs(v["expected"][m]-v["eligible"]) for v in primary])) for m in primary[0]["expected"]}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="stage",required=True)
    for stage,ks in (("prepare",("raw","base","out")),("freeze",("panel","training","base_forecast","out")),
                     ("score",("panel","forecast","out"))):
        a=sub.add_parser(stage)
        for k in ks:a.add_argument(k,type=Path)
    a=p.parse_args()
    if a.stage=="prepare":v=prepare(a.raw,load(a.base))
    elif a.stage=="freeze":
        panel=load(a.panel)
        if panel["released_donor_hash"]!=sha256(a.training.read_bytes()).hexdigest():raise ValueError("Donor history hash mismatch")
        v=freeze(panel,load(a.training)["groups"],load(a.base_forecast))
    else:
        v=score(load(a.panel),load(a.forecast));v["forecast_sha256"]=sha256(a.forecast.read_bytes()).hexdigest()
    save(a.out,v)
