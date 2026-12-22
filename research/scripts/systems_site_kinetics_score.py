"""Study 660. Compare frozen site response trajectories, paired by substrate."""
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import subprocess
import time

import numpy as np

from vhcell.systems_field import build_field, _summaries

ROOT=Path(__file__).resolve().parents[1]
PLAN="a9e607dbd22ac7be355922b7827316e6f9cb775cc0c68bf538725b439edf5057"
PRIOR="336bfaeee7b01f22692466133f6b9d4bacd1589ea844a83b55de7c0ea5dc3b1d"
DESIGN="5c961def692b63d2417e0cc62c30e1b1750af5f513c118718333c970aeef507c"
GRAPH="49c295c23d778fc5cb3047f2091a83cd6110a1e323f418d0c2d72270dde8e4f1"
STRUCTURAL="56fad22a789d6835092e6ce8c64e9c48bfc004a0dccbf30b1813db230007f9f2"
PRIMARY={"Feng60.main.direct","Gross.main.direct"}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def resources():
    """Only start a new field under normal memory pressure on the archive host."""
    if sys.platform=="darwin":
        while subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip()!=b"1":
            time.sleep(8)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verified(path,pin):
    require(digest(path)==pin,"Changed source "+str(path))
    return path


def validate(a,design,runs):
    require(all(np.array_equal(a[k],v) for k,v in design.items()),"Changed design")
    direct,total=a["by_run"],a["total_by_run"]
    y=direct.mean(0)
    require(direct.shape==total.shape==(runs,len(a["channel"]),len(a["minutes"]))
            and not np.isinf(direct).any() and not np.isinf(total).any()
            and np.array_equal(y,a["log2fc"],equal_nan=True)
            and np.array_equal((direct-total).mean(0),a["corrected"],equal_nan=True)
            and np.array_equal(a["finite"],np.isfinite(y))
            and np.array_equal(a["complete"],np.isfinite(y).all(1)),
            "Mismatched contrasts, run axes or missingness")


def project(a,minutes,pred):
    first,second=a["site1"],a["site2"]
    require(np.array_equal(minutes,np.r_[0,a["minutes"]]) and pred.shape[1]==len(minutes)
            and min(first)>=0 and min(second)>=-1 and max(first.max(),second.max())<pred.shape[2]
            and np.isfinite(pred).all(),"Wrong site, time or forecast")
    result=pred[:,1:,first].transpose(0,2,1).copy()
    dual=second>=0
    result[:,dual]=(result[:,dual]+pred[:,1:,second[dual]].transpose(0,2,1))*.5
    return result


def catalytic(a,g,status):
    """Classify sites on represented sources before using any outcome."""
    modeled=g["enzyme_node"]>=0
    removal=g["operation"]<0
    kept=modeled & (removal | (status>=0))
    labels=dict(supported=modeled & (status==1),contrary=modeled & ~removal & (status==-1),
                nonself=kept & ~g["self_edge"],phosphatase=kept & removal)
    def either(mask):
        sites=g["site"][mask]
        return np.isin(a["site1"],sites)|np.isin(a["site2"],sites)
    return {k:either(v) for k,v in labels.items()}


def panels(panel,a,strata):
    early=panel!="Gross"
    all_rows=np.ones(len(a["channel"]),bool)
    sets=(dict(main=~a["prior_gene"],time=~a["prior_time_target"],all=all_rows,
               prior=a["prior_gene"]) if early else
          dict(main=a["stratum"]=="core",eight=a["stratum"]!="exposed",all=all_rows,
               additional=a["stratum"]=="additional",exposed=a["stratum"]=="exposed"))
    out={}
    for name,base in sets.items():
        direct=base & a["complete"]
        matched=direct & np.isfinite(a["corrected"]).all(1)
        out[name+".direct"]=a["log2fc"],direct,False
        out[name+".matched"]=a["log2fc"],matched,False
        out[name+".corrected"]=a["corrected"],matched,False
        if early:
            for j,run in enumerate(a["by_run"]):
                out[name+f".r{j+1}"]=run,direct,False
                out[name+f".corrected_r{j+1}"]=run-a["total_by_run"][j],matched,False
        if name=="main":
            out["main.equal"]=a["log2fc"],direct,True
            for key,mask in strata.items():
                out[f"main.{key}"]=a["log2fc"],direct & mask,False
                out[f"main.without_{key}"]=a["log2fc"],direct & ~mask,False
            if early:
                for key in ("site_free","all"):
                    out["main.corrected_"+key]=a["corrected"],matched & (a["total_policy"]==key),False
    return out


def nominal(program,labels,pred):
    require(labels[0]=="balance","Wrong primary model")
    indices={0}
    if program=="Gross":
        j=labels.index("alternate_medium")
        if np.array_equal(pred[0],pred[j]):
            indices.add(j)
    return indices


def groups(spec,nominees):
    parts=dict(single=[],pair=[],own_pairs=[])
    for k,(i,j,_) in enumerate(spec):
        if i==j:
            if i not in nominees:
                parts["single"].append(k)
        else:
            parts["own_pairs" if {i,j}&nominees else "pair"].append(k)
    parts["field"]=parts["single"]+parts["pair"]
    require(all(parts.values()),"Incomplete rival field")
    return parts


def secondary(parts,spec,labels,pred):
    """Exclude only exact symbolic copies from the separately registered sensitivity."""
    coeff={"zero":0,"reverse":-1,"scale10":Fraction(1,10),"scale25":Fraction(1,4),
           "scale50":Fraction(1,2),"scale200":2}
    distinct=[]
    for k in parts["field"]:
        i,j,w=spec[k]
        left,right=coeff.get(labels[i]),coeff.get(labels[j])
        if i!=j and left is not None and right is not None and Fraction(w)*(left-right)+right==1:
            require(np.array_equal(w*pred[i]+(1-w)*pred[j],pred[0]),"Broken symbolic identity")
        else:
            distinct.append(k)
    require(len(distinct)==len(parts["field"])-1,"Unexpected number of symbolic copies")
    parts["distinct"]=distinct


def metrics(y,p,genes,spec,equal,chunk=32):
    """Mix before comparing. Keep grouped absolute totals for the paired resamples."""
    require(y.shape==p.shape[1:] and len(y)==len(genes)>0 and
            np.isfinite(y).all() and np.isfinite(p).all(),"Noncomplete panel")
    order=np.argsort(genes,kind="stable")
    _,starts,counts=np.unique(genes[order],return_index=True,return_counts=True)
    truth,pred=y[order],p[:,order]
    sizes=counts*y.shape[1]
    weight=(np.repeat(1/counts,counts) if equal else np.ones(len(y)))[:,None]
    signs=np.sign(truth)
    nonzero=(weight*(truth!=0)).sum()
    totals=np.empty((len(counts),len(spec)))
    calls=np.empty(len(spec),int)
    direction=np.full(len(spec),np.nan)
    for k in range(0,len(spec),chunk):
        sl=slice(k,k+chunk)
        block=np.stack([w*pred[i]+(1-w)*pred[j] for i,j,w in spec[sl]])
        totals[:,sl]=np.add.reduceat(abs(block-truth).sum(2),starts,axis=1).T
        calls[sl]=np.count_nonzero(block,axis=(1,2))
        if nonzero:
            # Abstentions receive half credit on a nonzero response.
            direction[sl]=.5+.5*(np.sign(block)*signs*weight).sum((1,2))/nonzero
    if equal:
        totals/=sizes[:,None]
        sizes=np.ones(len(sizes))
    return totals,sizes,dict(mae=totals.sum(0)/sizes.sum(),direction=direction,calls=calls)


def weights(width,draws):
    rng=np.random.default_rng(660)
    w=np.zeros((draws+1+width,width))
    w[0]=1
    w[1:width+1]=1-np.eye(width)
    for k in range(0,draws,1024):
        n=min(1024,draws-k)
        slots=rng.integers(width,size=(n,width))+np.arange(n)[:,None]*width
        w[width+1+k:width+1+k+n]=np.bincount(slots.ravel(),minlength=n*width).reshape(n,width)
    return w


def infer(totals,sizes,names,parts,draws,chunk=64):
    """Compute each fixed difference and reselect all four groups in every draw."""
    width=len(sizes)
    require(totals.shape==(width,len(names)) and (sizes>0).all() and width,
            "Incorrect group sums")
    if width==1:
        loss=totals[0]/sizes[0]
        all_groups={name:[k] for k,name in enumerate(names) if k}
        all_groups.update(parts)
        rows={}
        for name,idx in all_groups.items():
            winner=min(idx,key=lambda k:loss[k])
            best=loss[winner]
            gain=best-loss[0]
            row=dict(model=names[0],comparison=name,rivals=len(idx),winner=names[winner],
                     loss=float(loss[0]),rival_loss=float(best),gain=float(gain),
                     gain_pct=float(100*gain/best) if best>0 else None,
                     draws=0,omissions=[],undefined=0)
            for level in ("95","97_5"):
                for tail in ("lower","upper","lower_pct","upper_pct"):
                    row[tail+"_"+level]=None
            rows[name]=row
        return rows
    w=weights(width,draws)
    w/= (w@sizes)[:,None]
    chosen=w@totals[:,0]
    best=np.full((len(w),len(parts)),np.inf)
    winners=[None]*len(parts)
    selections=[set(indices) for indices in parts.values()]
    rows={}
    for start in range(1,len(names),chunk):
        ids=range(start,min(len(names),start+chunk))
        values=w@totals[:,ids]
        labels=[names[j] for j in ids]
        for j,selection in enumerate(selections):
            loc=[q for q,idx in enumerate(ids) if idx in selection]
            if loc:
                winner=min(loc,key=lambda q:values[0,q])
                if values[0,winner]<best[0,j]:
                    winners[j]=labels[winner]
                np.minimum(best[:,j],values[:,loc].min(1),out=best[:,j])
        for r in _summaries(labels,chosen,values,labels,[1]*len(labels),width,draws,names[0]):
            rows[r["comparison"]]=r
    for r in _summaries(list(parts),chosen,best,winners,list(map(len,parts.values())),
                        width,draws,names[0]):
        rows[r["comparison"]]=r
    return rows


def load(base,forecast_pin,reference_pin):
    """Authenticate both forecasts before opening the post-lock panel receipt."""
    folder=lambda tag:base/("2026-12-18-systems-"+tag)
    issued=folder("site-kinetics")/"issued"
    design=folder("site-reference")/"issued"
    scores=folder("site-reference")/"score_only"
    network=folder("phosphosites")/"issued"
    def receipt(path,pin):
        return json.loads(verified(path,pin).read_bytes())
    def packet(path,pin):
        with np.load(verified(path,pin),allow_pickle=False) as archive:
            return dict(archive)
    lock=receipt(issued/"issued.json",forecast_pin)
    verified(ROOT/"docs/repeat_systems_site_kinetics_test_plan.md",PLAN)
    verified(folder("site-kinetics-test")/"assessment.md",PLAN)
    verified(folder("site-kinetics-test")/"structural.md",STRUCTURAL)
    verified(ROOT/"docs/repeat_systems_site_kinetics_plan.md",PRIOR)
    require(lock["study"]==659 and lock["plan"]==PRIOR and lock["graph"]==GRAPH
            and lock["classes"]==DESIGN and lock["nominee"]==lock["methods"][0]=="balance"
            and set(lock["files"])=={"Feng.npz","Gross.npz"},"Wrong forecast lock")
    graph=packet(network/"graph.npz",receipt(network/"issued.json",GRAPH)["files"]["graph.npz"])
    meta=receipt(design/"issued.json",DESIGN)
    verified(ROOT/"docs/systems_site_reference_plan.md",meta["plan"])
    c=packet(design/"classes.npz",meta["files"]["classes.npz"])
    require(all(np.array_equal(graph[k],c[k]) for k in ("site","operation","enzyme_gene","enzyme_accession"))
            and np.isin(c["compatibility"],[-1,0,1]).all(),"Class annotations changed")
    predictions={}
    for site in ("Feng","Gross"):
        f=packet(issued/(site+".npz"),lock["files"][site+".npz"])
        pred=f["predictions"]
        require(f["names"].tolist()==lock["methods"] and len(set(lock["methods"]))==len(pred)
                and pred.shape==(len(lock["methods"]),len(f["minutes"]),4937)
                and pred.dtype==np.float64 and np.isfinite(pred).all() and not pred[:,0].any()
                and lock["panels"][site]["precision"]<=.001
                and all(np.array_equal(f[k],graph[k]) for k in ("accession","residue","position"))
                and np.allclose(np.log2(f["occupancy"]*2),pred[0],rtol=0,atol=2e-15)
                and not pred[lock["methods"].index("zero")].any(),"Incorrect frozen axis or model")
        _,spec=build_field(lock["methods"])
        secondary(groups(spec,nominal(site,lock["methods"],pred)),spec,lock["methods"],pred)
        predictions[site]=f
    # The reference pin comes from the independent extractor, after authorization.
    reference=receipt(scores/"reference.json",reference_pin)
    require(reference["study"]==656 and reference["forecast"]==forecast_pin and
            reference["design"]==DESIGN,"Unmatched assay and forecast")
    assays={}
    for key in ("Feng60","Feng19","Gross"):
        filename=key+".npz"
        a=packet(scores/filename,reference["files"][filename])
        roster=packet(design/filename,meta["files"][filename])
        validate(a,roster,1 if key=="Gross" else 2)
        for field in ("site1","site2"):
            mask=a[field]>=0
            idx=a[field][mask]
            require(np.array_equal(graph["genes"][graph["substrate_gene"][idx]],a["gene"][mask]),
                    "Incorrect substrate")
        assays[key]=a,catalytic(a,graph,c["compatibility"])
    return predictions,assays


def profiles(a,p,mask,names):
    rows=[]
    for i,method in enumerate(names):
        for j in np.flatnonzero(mask):
            for t,minute in enumerate(a["minutes"]):
                observed=a["log2fc"][j,t]
                guess=p[i,j,t]
                rows.append(dict(method=method,gene=a["gene"][j],channel=a["channel"][j],
                                 minute=int(minute),observed=observed,predicted=guess,error=abs(guess-observed),
                                 direction=.5+.5*np.sign(guess)*np.sign(observed) if observed else None))
    return rows


def save(path,content):
    text=json.dumps(content,allow_nan=False,separators=(",",":"))+"\n"
    with path.open("xb") as f:
        f.write(gzip.compress(text.encode(),compresslevel=2,mtime=0) if path.suffix==".gz" else text.encode())


def read_output(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def table(path,rows):
    with path.open("x",newline="") as f:
        output=csv.DictWriter(f,fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def evaluate(path,a,y,p,take,equal,names,spec,parts,draws):
    genes=a["gene"][take]
    unique=np.unique(genes)
    totals,sizes,points=metrics(y[take],p[:,take],genes,spec,equal)
    rows=infer(totals,sizes,names,parts,draws)
    # Keep every deletion gain for singles and reselected groups, bounds for each fixed mix.
    for j,key in enumerate(names):
        if not j:
            continue
        row=rows[key]
        if spec[j][0]!=spec[j][1]:
            values=row.pop("omissions")
            row["min_drop"]=min(values) if values else None
            row["max_drop"]=max(values) if values else None
    summary=dict(channels=len(genes),substrates=len(unique),observations=int(y[take].size),
                 nonzero=int(np.count_nonzero(y[take])),draws=rows["field"]["draws"])
    save(path,dict(summary=summary,channels=a["channel"][take].tolist(),genes=unique.tolist(),
         comparisons=rows,mae=points["mae"].tolist(),calls=points["calls"].tolist(),
         direction=[float(v) if np.isfinite(v) else None for v in points["direction"]]))
    return summary


def report(path,label,summary):
    record=read_output(path)
    output=[]
    for key in ("single","pair","field","own_pairs","distinct"):
        row=record["comparisons"][key].copy()
        gains=row.pop("omissions")
        output.append(dict(panel=label,**summary,**{k:v for k,v in row.items() if k!="draws"},
                           min_drop=min(gains) if gains else None,max_drop=max(gains) if gains else None,
                           positive=sum(g>0 for g in gains),direction=record["direction"][0]))
    return output


def assess(base,dest,forecast_pin,reference_pin):
    predictions,assays=load(base,forecast_pin,reference_pin)
    sources=("scripts/systems_site_kinetics_score.py","tests/test_systems_site_kinetics_score.py",
             "src/vhcell/systems_field.py","src/vhcell/systems_comparison.py")
    roster=lambda:{k:digest(ROOT/k) for k in sources}
    code=roster()
    dest.mkdir()
    details,summary,counts,cache={},[],[],{}
    for panel,(a,strata) in assays.items():
        program="Gross" if panel=="Gross" else "Feng"
        issued=predictions[program]
        labels=issued["names"].tolist()
        names,spec=build_field(labels)
        parts=groups(spec,nominal(program,labels,issued["predictions"]))
        secondary(parts,spec,labels,issued["predictions"])
        if program not in details:
            details[program]=dict(names=names,parts=parts,labels=labels)
        p=project(a,issued["minutes"],issued["predictions"])
        sets=panels(panel,a,strata)
        counts.append(dict(panel=panel,roster=len(p[0]),complete=int(a["complete"].sum()),
                           missing=int((~a["finite"]).sum()),prior_gene=int(a["prior_gene"].sum()),
                           complete_corrected=int(np.isfinite(a["corrected"]).all(1).sum())))
        for tag,(y,take,equal) in sets.items():
            label=panel+"."+tag
            log={}
            details[label]=log
            if not take.any():
                log["empty"]=True
                continue
            if label in PRIMARY:
                table(dest/(label+".csv"),profiles(a,p,take,labels))
            # Exact repeats share a single score packet. Cache keys include the assay axis.
            key=(panel,tuple(np.flatnonzero(take)),equal,sha256(y[take].tobytes()).hexdigest())
            for draws in (16384,65536):
                if draws==65536 and (label not in PRIMARY or not favorable):
                    break
                filename=f"{label}.{draws}.json.gz"
                if (key,draws) not in cache:
                    resources()
                    print(filename,flush=True)
                    info=evaluate(dest/filename,a,y,p,take,equal,names,spec,parts,draws)
                    cache[key,draws]=filename,info
                filename,info=cache[key,draws]
                log[str(draws)]=filename
                grouped=report(dest/filename,label,info)
                summary.extend(grouped)
                favorable=any(row["gain"]>0 for row in grouped if row["comparison"] in ("field","distinct"))
    table(dest/"coverage.csv",counts)
    table(dest/"summary.csv",summary)
    save(dest/"index.json",details)
    require(roster()==code,"Scoring code changed")
    files={f.name:digest(f) for f in sorted(dest.iterdir())}
    save(dest/"assessment.json",dict(study=660,plan=PLAN,structural=STRUCTURAL,forecast=forecast_pin,reference=reference_pin,
                                     design=DESIGN,code=code,files=files))
    print(digest(dest/"assessment.json"),flush=True)


if __name__=="__main__":
    assess(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
