"""Study 876, independent arithmetic using the fixed forecast and outcome columns."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import pdist

ROOT = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-division-renewal")
FIELD = ROOT/"assessment"


def pinned(path,pin):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=pin:
            raise ValueError(f"Digest mismatch {path.name}")
    return path


def exact_counts(n):
    """Count ordered empirical resamples by adding one recording at a time."""
    counts = {(0,)*n:1}
    for _ in range(n):
        following = Counter()
        for row,freq in counts.items():
            for j in range(n):
                revised = list(row)
                revised[j] += 1
                following[tuple(revised)] += freq
        counts = following
    return np.array(list(counts))/n,np.array(list(counts.values()))


def exact_weights(n):
    row,mass = exact_counts(n)
    return np.repeat(row,mass,axis=0)


def intervals(values):
    q = np.quantile(values,[.025,.975,.0125,.9875,.003125,.996875]).reshape(3,2)
    return dict(zip(["95","975","99375"],q))


def records(field,hour,lag,p,nominee,mask):
    use = np.flatnonzero(lag>=0) if mask=="resolved" else np.arange(len(field))
    times = (field.astype(np.int64)*1000+hour.astype(np.int64))[use]
    _,group,size = np.unique(times,return_inverse=True,return_counts=True)
    shuffled = np.bincount(group,weights=nominee[use])/size
    y = (lag[use]>0).astype(float)
    randomized = nominee[use]**2+y*(1-2*shuffled[group])
    units,idx,count = np.unique(field[use],return_inverse=True,return_counts=True)
    own = np.bincount(idx,weights=(nominee[use]-y)**2)/count
    chance = np.bincount(idx,weights=randomized)/count
    i,j = np.triu_indices(len(p.T),1)
    means = np.empty((len(units),len(i)+len(p.T)))
    for k in range(len(units)):
        rows = use[idx==k]
        values = p[rows]
        single = ((values-(lag[rows]>0)[:,None])**2).mean(axis=0)
        # The average of the two squared losses minus their dispersion.
        paired = (single[i]+single[j])/2-pdist(values.T,"sqeuclidean")/(4*len(rows))
        means[k]=np.r_[single,paired]
    return units,own,chance,means,use,idx,count


def reselect(loss,assignment,names,labels):
    sharing = ["pooled_shared","pooled_flat","pooled_recent","blend_flat","blend_recent","pooled_boost",
               "blend_boost","shared_motion"]+names[names.index("unrestricted_age"):names.index("truncated_age")+1]
    local = [k for k,label in enumerate(labels) if not set(label.split("+")).intersection(sharing)]
    prior = [k for k,label in enumerate(labels) if "renewal_" not in label]
    assert len(prior)==20503 and len(local)==17955
    n = len(assignment)
    if n==275:
        weights = np.random.default_rng(876).multinomial(275,np.full(275,1/275),size=16384)/275
        mass = np.ones(16384,dtype=int)
    else:
        weights,mass = exact_counts(n)
    omit = (1-np.eye(n))/(n-1)
    complete = np.vstack([np.ones(n)/n,omit,weights])
    keys = names+["full","singles","original","public","prior","local","assignment"]
    reduced = np.empty((len(complete),len(keys)))
    for start in range(0,len(complete),256):
        take = slice(start,start+256)
        w = complete[take]
        block = (loss.T@w.T).T
        reduced[take] = np.column_stack([block[:,:208],block.min(1),block[:,:208].min(1),
            block[:,:26].min(1),block[:,24:26].min(1),block[:,prior].min(1),block[:,local].min(1),w@assignment])
    return keys,reduced,complete,mass


def review(site,mask,archive,summary):
    names=archive["names"].tolist()
    f,h,lag,p,nominee=(archive[k] for k in ("field","hour","lag","p","nominee"))
    units,own,chance,loss,use,idx,count=records(f,h,lag,p,nominee,mask)
    n=len(units)
    assert n==summary["units"] and len(use)==summary["n"]
    assert np.count_nonzero(lag[use]>0)==summary["events"] and np.count_nonzero(lag[use]<0)==summary["interruptions"]
    labels=names+[a+"+"+b for j,a in enumerate(names) for b in names[j+1:]]
    with np.load(FIELD/f"{site}_{mask}.npz") as saved:
        np.testing.assert_array_equal(saved["labels"],labels)
        np.testing.assert_array_equal(saved["units"],units)
        discrepancies=[float(np.max(np.abs(saved[k]-v))) for k,v in
                       [("loss",loss),("candidate",own),("chance",chance)]]
    assert len(labels)==summary["rivals"] and max(discrepancies)<2e-12
    ranks = 1+int(np.sum(loss.mean(0)<own.mean()-1.e-14))
    assert ranks==summary["rank"] and not summary["ties"]
    keys,table,weights,mass = reselect(loss,chance,names,labels)
    assert sum(mass)==summary["draws"] and set(keys)==set(summary["comparisons"])
    ref=weights@own
    largest=abs(float(ref[0]-summary["nominee"]))
    for col,name in enumerate(keys):
        row=summary["comparisons"][name]
        rival=table[:,col]
        gain=rival-ref
        check=[abs(row["gain"]-gain[0]),abs(row["brier"]-rival[0]),
               abs(row["pct"]-100*gain[0]/rival[0]),
               abs(row["omission"][0]-gain[1:n+1].min()),abs(row["omission"][1]-gain[1:n+1].max())]
        if name!="assignment":
            check.append(abs(loss[:,labels.index(row["winner"])].mean()-rival[0]))
        draws=gain[n+1:]
        rivals=rival[n+1:]
        assert mass[rivals<=0].sum()==row["undefined"]
        for key in ["absolute","relative"]:
            if key=="relative" and (rivals<=0).any():
                assert row[key] is None
                continue
            delta=draws if key=="absolute" else 100*draws/rivals
            if n<=7:
                delta=np.repeat(delta,mass)
            for level,pair in intervals(delta).items():
                check.append(float(np.max(abs(np.asarray(row[key][level])-pair))))
        largest=max(largest,*check)
    for name,item in summary["components"].items():
        winner=summary["comparisons"][name]["winner"]
        rival=p[use][:,[names.index(k) for k in winner.split("+")]].mean(1)
        gaps = (rival-nominee[use])*(rival+nominee[use]-2*(lag[use]>0))/(n*count[idx])
        for k,selected in zip(["event","negative","interrupted"],[lag[use]>0,lag[use]==0,lag[use]<0]):
            largest=max(largest,abs(float(gaps[selected].sum()-item[k])))
    assert largest<1.e-8
    return dict(panel=site,mask=mask,points=len(labels)+1,contrasts=len(keys),rank=ranks,
                max_recording_error=max(discrepancies),max_numeric_error=largest)


def verify(pin):
    result=json.loads(pinned(FIELD/"scores.json",pin).read_text())
    issued=json.loads(pinned(ROOT/"issued/issued.json",result["issued"]).read_text())
    for name,digest in result["files"].items():
        pinned(FIELD/name,digest)
    reviews=[]
    for site,entry in issued["sites"].items():
        path=pinned(ROOT/f"issued/{site}.npz",entry["file"])
        with np.load(path) as src,np.load(FIELD/f"{site}.npz") as file:
            archive=dict(file)
            np.testing.assert_array_equal(src["pred"],np.column_stack([archive["p"][:,-6:],archive["nominee"]]))
            for k in ["field","hour"]:
                np.testing.assert_array_equal(src[k],archive[k])
        for mask in ("all","resolved"):
            record=review(site,mask,archive,result["panels"][site][mask])
            reviews.append(record)
            print(record,flush=True)
        del archive
    both=[result["panels"][s]["all"]["comparisons"] for s in ("Clemson20","Granada")]
    assert result["passed"]==all(min(d["full"]["absolute"]["99375"][0],d["full"]["omission"][0])>0 for d in both)
    for name,flag in result["component_checks"].items():
        assert flag==all(item[name]["absolute"]["975"][0]>0 for item in both)
    save=ROOT/"verification.json"
    with save.open("x") as stream:
        print(json.dumps(dict(study=876,scores=pin,records=reviews,decisions=True),indent=2),file=stream)
    print("Verified",hashlib.sha256(save.read_bytes()).hexdigest())


if __name__=="__main__":
    verify(*sys.argv[1:])
