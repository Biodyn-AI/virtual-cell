"""Study 861. Recompute from the four raw forecast files without project imports or screening."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
import numpy as np


SERIES=["GSE33538","GSE53405","GSE14987"]
SINGLES=["860."+s for s in ("rank linear conventional without_transport statistical transport midpoint "
                            "direct no_history no_line flat ridge boost kernel mean median zero").split()]
RANK="d7282387b13650daa14a04881bc1511f2872cbfbf83de53b4c41de8aa9720efa"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def near(actual,expected):
    check(np.allclose(actual,expected,rtol=0,atol=2e-10),"Numerical discrepancy")


def registry(names):
    order=list(SINGLES)
    members=[(i,i,4) for i in range(17)]
    for i in range(17):
        for j in range(i+1,17):
            for q in (1,2,3):
                order.append(f"{q*25}%:{SINGLES[i]}+{SINGLES[j]}")
                members.append((i,j,q))
    check(order==names,"Method ordering")
    controls={2,4,10,11,12,13,14,15,16}
    groups={"field":[k for k,(i,j,_) in enumerate(members) if i!=0],
            "own_pairs":list(range(17,65)),"unrestricted":list(range(1,425)),"single":list(range(1,17)),
            "controls":[k for k,(i,j,_) in enumerate(members) if i in controls and j in controls]}
    return members,groups


def rebuild(y,p,chrom,cols,names):
    members,_=registry(names)
    labels=sorted(set(chrom[~np.isnan(y[:,cols]).all(1)].tolist()))
    values=np.empty((len(cols),len(labels),len(names)))
    counts=np.empty((len(cols),len(labels)),int)
    for pos,column in enumerate(cols):
        valid=np.isfinite(y[:,column])
        index=np.searchsorted(labels,chrom[valid])
        counts[pos]=np.bincount(index,minlength=len(labels))
        target=y[valid,column]
        x=p[:,:,column][:,valid]
        for k,(i,j,q) in enumerate(members):
            pred=x[i] if i==j else (q*x[i]+(4-q)*x[j])/4
            values[pos,:,k]=np.bincount(index,weights=np.abs(pred-target),minlength=len(labels))
    return values,counts,labels


def review(v,n,names,rows,draws):
    """No dominated-rival shortcut. Every chromosome draw compares all 425 forecasts."""
    _,groups=registry(names)
    width=n.shape[1]
    ids=np.random.default_rng(637).integers(width,size=(draws,width))
    weights=np.vstack([np.ones(width),1-np.eye(width),*(np.bincount(r,minlength=width) for r in ids)])
    fixed=set(range(17))|{names.index(r["winner"]) for r in rows}
    ledger={k:np.empty(len(weights)) for k in (*fixed,*groups)}
    for start in range(0,len(weights),512):
        sl=slice(start,start+512)
        w=weights[sl]
        matrix=sum((w@losses)/(w@sizes)[:,None] for losses,sizes in zip(v,n))/len(v)
        for k in fixed:
            ledger[k][sl]=matrix[:,k]
        for label,idx in groups.items():
            ledger[label][sl]=matrix[:,idx].min(1)
    expected={(m,k) for m in (0,5) for k in range(17) if k!=m}|{(0,k) for k in groups}
    previous=set()
    for r in rows:
        model=names.index(r["model"])
        key=r["comparison"]
        selection=key if key in groups else names.index(key)
        check((model,selection) not in previous,"Duplicate comparison")
        previous.add((model,selection))
        winner=names.index(r["winner"])
        allowed=groups.get(selection,[selection])
        check(winner in allowed and r["rivals"]==len(allowed) and r["draws"]==draws,"Roster")
        base=ledger[selection]
        choice=ledger[model]
        margin=base-choice
        near([r["loss"],r["rival_loss"],r["gain"],ledger[winner][0]],[choice[0],base[0],margin[0],base[0]])
        near(r["omissions"],margin[1:1+width])
        if base[0]:
            near(r["gain_pct"],100*margin[0]/base[0])
        else:
            check(r["gain_pct"] is None,"Undefined percentage")
        check(r["undefined"]==int((base[-draws:]==0).sum()),"Undefined draws")
        for suffix in ("","_pct"):
            sample=margin[-draws:]
            if suffix and r["undefined"]:
                check(all(r[f"{side}_pct_{tag}"] is None for side in ("lower","upper")
                          for tag in ("95","97_5","98_75")),"Invalid zero-rival interval")
                continue
            if suffix:
                sample=sample/base[-draws:]*100
            bounds=np.percentile(sample,[2.5,97.5,1.25,98.75,.625,99.375])
            near([r[side+suffix+"_"+tag] for tag in ("95","97_5","98_75") for side in ("lower","upper")],bounds)
    check(expected<=previous,"Missing required comparison")
    return len(rows)


def signed(path,pin):
    check(sha256(path.read_bytes()).hexdigest()==pin,"Changed source")
    return path


def read(root,pin):
    location=root/"2026-12-19-systems-egf-rank"
    joint=json.loads(signed(location/"issued/issued.json",pin).read_bytes())
    with np.load(signed(location/"issued/predictions.npz",joint["files"]["predictions.npz"])) as f:
        chrom=f["chromosome"]
        groups=np.array([(int(s) if s.isdecimal() else {"X":23,"Y":24}.get(s,0))%4 for s in chrom])
        combined=f["pred"]
        check(["860."+s for s in f["names"]]==SINGLES and f["series"].tolist()==SERIES,"Wrong methods")
    p=np.full_like(combined,np.nan)
    for k in range(4):
        folder=location/f"fold{k}"
        receipt=json.loads(signed(folder/"issued.json",joint["inputs"][str(k)]).read_bytes())
        with np.load(signed(folder/"predictions.npz",receipt["files"]["predictions.npz"])) as f:
            check(np.array_equal(f["ids"],np.flatnonzero(groups==k)),"Wrong fold")
            p[:,groups==k]=f["pred"]
    check(np.array_equal(p,combined) and np.isfinite(p).all(),"Join failure")
    folder=root/"2026-12-19-systems-egf-rank-folds/issued"
    receipt=json.loads(signed(folder/"issued.json",RANK).read_bytes())
    y=np.full((len(chrom),3),np.nan)
    for j,key in enumerate(SERIES):
        for k in range(4):
            path=f"{key}/fold{k}.npz"
            with np.load(signed(folder/"truth"/path,receipt["truth"][path])) as f:
                check((groups[f["test"]]==k).all(),"Wrong target block")
                y[f["test"],j]=f["y"]
    return y,p,chrom


def replay(dest,pin,comparison):
    folder=dest/"scores"
    report=json.loads(gzip.decompress(signed(folder/"comparisons.json.gz",comparison).read_bytes()))
    names=report["names"]
    check(report["issued"]==pin and report["prior"]==RANK and registry(names)[1]==report["groups"],"Source identity")
    for item in ("points","summary","metrics"):
        signed(folder/(item+".csv"),report[item])
    y,p,chrom=read(dest.parent,pin)
    votes=[]
    comparisons=0
    for endpoint,cols in zip([*SERIES,"Weizmann"],([0],[1],[2],[0,1])):
        panel=report["panels"][endpoint]
        v,n,labels=rebuild(y,p,chrom,cols,names)
        with np.load(signed(folder/(endpoint+".npz"),panel["totals"])) as f:
            check(labels==f["chromosome"].tolist()==panel["chromosomes"] and np.array_equal(n,f["counts"]),
                  "Chromosome labels")
            near(f["values"],v)
        point=(v.sum(1)/n.sum(1)[:,None]).mean(0)
        order=np.argsort(point,kind="stable").argsort()+1
        check(len(panel["scores"])==425,"Missing score")
        for i,r in enumerate(panel["scores"]):
            check(r["name"]==names[i] and r["rank"]==order[i],"Point rank")
            near([r["mae"],r["gain_vs_zero"],r["gain_vs_zero_pct"]],
                 [point[i],point[16]-point[i],100*(point[16]-point[i])/point[16]])
        for draws in (16384,65536):
            rows=panel["runs"][str(draws)]
            comparisons+=review(v,n,names,rows,draws)
            votes.append({r["model"]+"/"+r["comparison"]:
                          (r["upper_97_5"]>=0 if endpoint in SERIES[:2] else
                           min(r["gain"],r["lower_97_5"],*r["omissions"])>0) for r in rows})
    decisions={key:all(row[key] for row in votes) for key in set.intersection(*(set(r) for r in votes))}
    check(decisions==report["decisions"],"Decision mismatch")
    output=dest/"verification.json"
    with output.open("x") as stream:
        print(json.dumps(dict(study=861,issued=pin,comparison=comparison,verified=True,points=1700,
                              paired_comparisons=comparisons,decisions=decisions),indent=2,sort_keys=True),file=stream)
    print("Verified",sha256(output.read_bytes()).hexdigest())


if __name__=="__main__":
    replay(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
