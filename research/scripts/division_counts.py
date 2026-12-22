"""Couple held-well six-hour daughter forecasts to conservation of observed nuclear counts."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import expit
from scipy.stats import rankdata

from lineage_clock import load,save
from min_mitosis_source import cdk2_at
from rb_cdk2_state import matrices
from rb_lineage_division import AGES,coefficients

ORIGINS=(6,12,18,24,30,36,42,46)
CAP=.048253471692702714
NAMES=("age_known","age_interaction")


def ledger(tracks):
    n=len(tracks)
    frames=max(int(c.trace_end) for c in tracks)
    visible=np.zeros((n,frames),bool)
    birth,mother,division=np.full((3,n),-1,int)
    for i,c in enumerate(tracks):
        lo,hi=int(c.trace_start)-1,int(c.trace_end)
        pixels=np.asarray(c.raw)
        if not 0<=lo<hi<=frames or pixels.ndim!=2 or pixels.shape[1]<2 or len(pixels)<hi:
            raise ValueError("Invalid raw tracking span")
        visible[i,lo:hi]=np.all(np.isfinite(pixels[lo:hi,:2]),axis=1)
    # Every matched division consumes one disappearance and two appearances.
    splits=np.zeros(frames,int)
    for i,c in enumerate(tracks):
        children=np.asarray(c.daughter,dtype=int).ravel()-1
        if len(children)!=2 or children[0]==children[1] or min(children)<0 or max(children)>=n:
            continue
        when=int(c.last_mito)-1
        if when!=int(c.trace_end) or not 0<when<frames or not visible[i,when-1]:
            continue
        if not all(int(tracks[j].mother)==i+1 and int(tracks[j].trace_start)==when+1 and
                   int(tracks[j].first_mito)==when+1 and visible[j,when] for j in children):
            continue
        if np.any(birth[children]>=0):
            raise ValueError("Duplicate reciprocal birth")
        birth[children],mother[children],division[i]=when,i,when
        splits[when]+=1
    starts=np.r_[0,(visible[:,1:]&~visible[:,:-1]).sum(0)]-2*splits
    ends=np.r_[0,(visible[:,:-1]&~visible[:,1:]).sum(0)]-splits
    if np.any(starts<0) or np.any(ends<0) or not np.array_equal(np.diff(visible.sum(0)),(splits+starts-ends)[1:]):
        raise ValueError("Tracking conservation failed")
    return visible,birth,mother,division,starts,ends,splits


def state_row(tracks,i,birth,mother,now):
    value=cdk2_at(getattr(tracks[i],"cdk2_trace",[]),birth[i]+1,now+1)
    if value is None:
        return None
    return [int(i+1),float(now-birth[i])/5,bool(birth[mother[i]]>=0),value]


def prepare(raw):
    known=load(raw/"hms_growth_adaptive_input.json.gz")
    files=sorted(raw.glob("cellinfo_*.mat"))
    if len(files)!=8:raise ValueError("Require the eight deposited sites")
    sites={}
    for path in files:
        if sha256(path.read_bytes()).hexdigest()!=known["sha256"][path.name]:
            raise ValueError("Raw source hash changed")
        tracks=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=["cells"])["cells"]
        vis,birth,mother,division,starts,ends,splits=ledger(tracks)
        counts=vis.sum(axis=0)
        if counts.tolist()!=known["Min"][path.stem]["counts"]:
            raise ValueError("Nuclear position count differs from earlier independent reconstruction")
        donor=[]
        for i in np.flatnonzero(birth>=0):
            for age in AGES:
                now=birth[i]+5*age
                if now+30>=len(counts) or not vis[i,now]:
                    continue
                row=state_row(tracks,i,birth,mother,now)
                if row is not None:
                    donor.append(row+[bool(now<division[i]<=now+30)])
        windows={}
        for hour in ORIGINS:
            now=5*hour;target=now+30
            visible=vis[:,now];aged=visible&(birth>=0)
            age=(now-birth)/5
            supported=aged&(age>=6)&(age<=30)
            features=[row for i in np.flatnonzero(supported) if (row:=state_row(tracks,i,birth,mother,now)) is not None]
            ids=np.array([r[0]-1 for r in features],int)
            events=(division>now)&(division<=target)
            labels=events[ids].tolist()
            eligible=int(sum(labels));other=int((visible&events).sum())-eligible;later=int((~visible&events).sum())
            sl=slice(now+1,target+1)
            A,D,S=(int(v[sl].sum()) for v in (starts,ends,splits))
            if S!=eligible+other+later or int(counts[target]-counts[now])!=S+A-D:
                raise ValueError("Population ledger and classified split totals disagree")
            windows[str(hour)]={"features":features,"N":int(counts[now]),"previous":int(counts[now-30]),"E":len(features),
                "unaged":int((visible&~aged).sum()),"young":int((aged&(age<6)).sum()),"old":int((aged&(age>30)).sum()),
                "missing_reporter":int(supported.sum())-len(features),
                "truth":{"N_end":int(counts[target]),"eligible":eligible,"other":other,"later":later,
                         "starts":A,"ends":D,"splits":S,"labels":labels}}
        sites[path.stem]={"well":path.stem.split("_")[1],"training":donor,"windows":windows,
                          "n_frames":len(counts),"raw_sha256":known["sha256"][path.name]}
    return {"sites":sites}


def fitted(sites,held):
    donors={k:v["training"] for k,v in sites.items() if v["well"]!=held}
    if len(donors)!=6:
        raise ValueError("Require three independent donor wells")
    rows=[row for group in donors.values() for row in group]
    n=len(rows)
    weights=np.array([n/(len(donors)*len(group)) for group in donors.values() for _ in group])
    design=matrices(np.array([r[1] for r in rows]),np.array([r[2] for r in rows]),np.array([r[3] for r in rows]),np.zeros(n))
    return {k:coefficients(design[k],np.array([r[4] for r in rows],float),weights,False) for k in NAMES}


def risks(features,fit):
    if not features:return {k:np.array([]) for k in fit}
    age,flag,level=np.array([r[1:] for r in features],float).T
    if np.any((age<6)|(age>30)):raise ValueError("Unsupported age")
    ages=np.array(AGES)
    idx=np.clip(np.searchsorted(ages,age),1,len(ages)-1)
    f=(age-ages[idx-1])/(ages[idx]-ages[idx-1])
    lo=matrices(ages[idx-1],flag,level,np.zeros(len(age)))
    hi=matrices(ages[idx],flag,level,np.zeros(len(age)))
    return {k:(1-f)*expit(lo[k]@b)+f*expit(hi[k]@b) for k,b in fit.items()}


def nuisance(cohorts,held):
    """Normalize inside each donor well before averaging, giving all three wells equal weight."""
    by=defaultdict(list)
    for row in cohorts.values():
        if row["well"]!=held:by[row["well"]].append(row)
    ratios=[]
    for group in by.values():
        sums={k:sum(r[k] for r in group) for k in ("N","E","other","later","starts","ends","eligible")}
        if not 0<=sums["E"]<sums["N"]:raise ValueError("Unsupported donor denominator")
        ratios.append([sums["other"]/(sums["N"]-sums["E"]),sums["later"]/sums["N"],
                       (sums["starts"]-sums["ends"])/sums["N"],sums["eligible"]/sums["E"] if sums["E"] else np.nan])
    all_rates=np.array(ratios)
    out=all_rates[:,:3].mean(axis=0)
    available=all_rates[np.isfinite(all_rates[:,3]),3]
    return np.r_[out,available.mean() if len(available) else 0.]


def freeze(panel):
    sites=panel["sites"]; output={}
    for held in sorted({s["well"] for s in sites.values()}):
        fit=fitted(sites,held)
        predictions={}
        for hour in map(str,ORIGINS):
            donors={}
            for k,s in sites.items():
                if s["well"]==held:continue
                v=s["windows"][hour]
                donors[k]={"well":s["well"],"N":v["N"],"E":v["E"],**{j:x for j,x in v["truth"].items() if j!="labels"}}
            other,later,flow,eligible=nuisance(donors,held)
            by_well=defaultdict(list)
            for v in donors.values():by_well[v["well"]].append(v)
            fold=np.exp(np.mean([np.log((sum(v["N_end"] for v in g)+.5*len(g))/(sum(v["N"] for v in g)+.5*len(g))) for g in by_well.values()]))
            xy=np.array([[np.log2(v["N"]+.5),np.log2((v["N_end"]+.5)/(v["N"]+.5))] for v in donors.values()])
            mx,my=xy.mean(axis=0);dx,dy=(xy-xy.mean(axis=0)).T
            slope=np.mean(dx*dy)/(np.mean(dx*dx)+.25**2)
            for k,s in sites.items():
                if s["well"]!=held:continue
                v=s["windows"][hour]
                N,E,previous=v["N"],v["E"],v["previous"]
                # Only the receiver's feature and prefix keys are read in this loop.
                probability=risks(v["features"],fit)
                age=float(probability["age_known"].sum());measured=float(probability["age_interaction"].sum())
                residual=(N-E)*other+N*(later+flow)
                density=(N+.5)*2**(my+slope*(np.log2(N+.5)-mx))-.5
                pred={"persistence":N,"recent_linear":max(0.,2*N-previous),
                      "recent_exp":max(0.,(N+.5)**2/(previous+.5)-.5),"WT_clock":N*np.exp(6*CAP),
                      "matched_peers":(N+.5)*fold-.5,"density_peers":density,
                      "eligible_only":N+measured,"donor_fraction":N+residual+E*eligible,
                      "age_coupled":N+residual+age,"CDK2_coupled":N+residual+measured,
                      "density_age":density+age-E*eligible,"density_CDK2":density+measured-E*eligible}
                predictions[k+"|"+hour]={"pred":{m:float(max(0,p)) for m,p in pred.items()},
                    "risk":{m:v.tolist() for m,v in probability.items()},"ids":[r[0] for r in v["features"]],
                    "eligible_D":measured,"age_D":age,"empirical_D":float(E*eligible),"residual":float(residual),"flow":float(N*flow)}
        output[held]={"donor_sites":sorted(k for k,s in sites.items() if s["well"]!=held),"coefficients":fit,"predictions":predictions}
    return output


def score(panel,frozen):
    groups=defaultdict(list);rows={};risk_rows=defaultdict(list)
    for held,models in frozen.items():
        for key,p in models["predictions"].items():
            field,h=key.split("|");v=panel["sites"][field]["windows"][h];y=v["truth"]
            if p["ids"]!=[r[0] for r in v["features"]]:raise ValueError("Frozen recipient identities changed")
            pred={**p["pred"],"oracle_eligible":v["N"]+p["residual"]+y["eligible"],
                  "oracle_all_splits":v["N"]+p["flow"]+y["splits"]}
            record={k:v[k] for k in ("N","E","unaged","young","old","missing_reporter")}
            record.update({k:x for k,x in y.items() if k!="labels"})
            record.update(eligible_D=p["eligible_D"],age_D=p["age_D"],empirical_D=p["empirical_D"],pred=pred)
            rows[key]=record;groups[held+"|"+h].append(record)
            if h!="46":
                for m,prob in p["risk"].items():
                    risk_rows[field,m].extend(zip(y["labels"],prob))
    by_window={}
    for key,rr in groups.items():
        if len(rr)!=2:raise ValueError("Physical well lacks its two sites")
        sums={k:sum(r[k] for r in rr) for k in rr[0] if k!="pred"}
        sums["pred"]={m:sum(r["pred"][m] for r in rr) for m in rr[0]["pred"]}
        by_window[key]=sums
    def summarize(source,late=False):
        selected=[v for k,v in source.items() if (k.rsplit("|",1)[1]=="46")==late]
        return {m:{"MAE":float(np.mean([abs(v["pred"][m]-v["N_end"]) for v in selected])),
                   "log2_MAE":float(np.mean([abs(np.log2((v["pred"][m]+.5)/(v["N_end"]+.5))) for v in selected]))}
                for m in selected[0]["pred"]}
    risk={}
    for m in NAMES:
        b=[];a=[]
        for (site,name),pairs in risk_rows.items():
            if name!=m:continue
            y,p=np.array(pairs).T;y=y.astype(bool)
            b.append(np.mean((y-p)**2));n=y.sum()
            a.append((rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
        risk[m]={"site_mean_Brier":float(np.mean(b)),"site_mean_AUC":float(np.mean(a))}
    return {"fields":rows,"wells":by_window,"primary":summarize(by_window),"primary_fields":summarize(rows),
            "last_window":summarize(by_window,True),"eligible_scores":risk}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("prepare","freeze","score"))
    p.add_argument("input",type=Path);p.add_argument("out",type=Path);p.add_argument("--frozen",type=Path);a=p.parse_args()
    if a.stage=="prepare":answer=prepare(a.input)
    elif a.stage=="freeze":answer=freeze(load(a.input))
    else:
        if a.frozen is None:p.error("score requires a saved forecast")
        answer=score(load(a.input),load(a.frozen));answer["forecast_sha256"]=sha256(a.frozen.read_bytes()).hexdigest()
    save(a.out,answer)
