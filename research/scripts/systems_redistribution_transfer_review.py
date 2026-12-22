"""Study 824. Independent supplemental review. The only project dependency is review 820."""
import gzip
import hashlib
import json
import sys

import numpy as np

from scripts import systems_redistribution_blind_review as old


PLAN = "2c80edece01c95182c51f866d2e813471c1c245bfa20b15e4068967e70b29d6f"
SCORE_PLAN = "18f0abd4304a86e699cf698c599ab83845b13b8625ff5aabd8a3b5900a3acb58"
BASE = old.BASE
PREFIX = "2026-12-18-systems-redistribution-transfer-"
HERE = BASE/(PREFIX+"review")
CODE = ("docs/repeat_systems_redistribution_transfer_review_plan.md",
        "scripts/systems_redistribution_transfer_review.py","tests/test_systems_redistribution_transfer_review.py",
        "scripts/systems_redistribution_blind_review.py",old.HISTORY)
PREVIOUS = "f17760b1e4e0d910c189c5a552cc9d532ff1b40b89ead3709e799b9c51e4aa12"
CONTEXTS = ("pooled","domain","source")
ATLAS = [f"atlas_{context}_{kind}" for context in CONTEXTS for kind in ("ridge","boost","flat")]
ATLAS += [f"atlas_{context}_mean" for context in CONTEXTS]
EXTRA = ["transfer_"+tag for tag in "reliability context uniform no_atlas no_sequence assay permuted unscaled".split()]
METHODS = old.METHODS+ATLAS+EXTRA
NOMINEES = (*old.CANDIDATES,"transfer_reliability")
DECISION = "99_583333"
LEVELS = (*old.LEVELS,DECISION)
TAIL = .05/24
ALPHA = .05/(823*824*12)


def extend(original,atlas,transfer):
    fields = {"common","chromosome","groups"}
    p = original["predictions"]
    assert set(original)==fields|{"predictions"} and p.shape[0]==159
    for packet,labels in ((atlas,ATLAS),(transfer,EXTRA)):
        assert set(packet)==set(original)|{"labels"} and np.array_equal(packet["labels"],labels)
        assert all(np.array_equal(packet[k],original[k]) for k in fields)
        assert packet["predictions"].shape==(len(labels),*p.shape[1:]) and np.isfinite(packet["predictions"]).all()
    # The last three matched predictions average the corresponding three base fits.
    matched = atlas["predictions"]
    for k in range(3):
        assert np.max(abs(matched[k*3:k*3+3].mean(0)-matched[9+k]))<1.e-12
    return dict(original,predictions=np.concatenate((p,matched,transfer["predictions"])))


def rosters(names,terms):
    assert names[:179]==METHODS and len(names)==47972
    a,b = np.array([s[:2] for s in terms]).T
    singles = a==b
    earlier = np.isin(METHODS,old.REGRESSORS+["transport_flat"])
    matched = (159<=a)&(b<171)
    common = dict(singles=singles,pairs=~singles,controls=b<149,external=b<115,previous=b<159,
                  earlier_matched=earlier[a]&earlier[b],matched=matched,matched_single=matched&singles)
    out = {}
    for model in NOMINEES:
        i = names.index(model)
        other = np.arange(len(names))!=i
        eligible = (a!=i)&(b!=i)
        masks = dict(common,unrestricted=other,field=eligible,own_pairs=~eligible&~singles)
        out[model] = {k:np.flatnonzero(mask&other) for k,mask in masks.items()}
    return out


def interpolate(sorted_values,p):
    t = (len(sorted_values)-1)*p
    i = int(t)
    return float(sorted_values[i]+(t-i)*(sorted_values[i+1]-sorted_values[i]))


def differences(own,rival,draws):
    record = old.differences(own,rival,draws)
    gain = rival[-draws:]-own[-draws:]
    relative = None if record["undefined"] else 100*gain/rival[-draws:]
    for suffix,column in (("",gain),("_pct",relative)):
        values = np.sort(column) if column is not None else None
        for tag,p in (("lower",TAIL),("upper",1.-TAIL)):
            record[tag+suffix+"_"+DECISION] = None if values is None else interpolate(values,p)
    return record


def search(gain):
    values = np.sort(gain)
    n = len(values)
    expected,lower = {},{}
    for factor in (2,4,10,100,179,1000,47972):
        p = TAIL/factor
        expected[str(factor)] = n*p
        lower[str(factor)] = interpolate(values,p) if n*p>=1. else None
    return dict(nonpositive=int(np.count_nonzero(gain<=0)),minimum=float(values[0]),resolution=1/n,
                expected=expected,lower=lower)


def replay(labels,groups,x,n,reference,draws):
    weights = old.bags(len(n),draws)
    mass = weights@n
    flat = {(m,k):indices for m,lists in groups.items() for k,indices in lists.items()}
    minima,retained = old.best(x,n,flat,weights)
    point = (weights[:1]@x)[0]/mass[0]
    omissions = (weights[1:1+len(n)]@x)/mass[1:1+len(n),None]
    winners = {k:int(ix[point[ix].argmin()]) for k,ix in flat.items()}
    singles = {i for i,name in enumerate(labels) if "%:" not in name}
    fixed = singles | set(winners.values())
    def fixed_score(i):
        return weights@x[:,i]/mass
    obs = weights@reference/mass
    result = {"reference":{"688.zero":dict(model="reference",comparison="688.zero",
              winner="688.zero",rivals=1,**differences(obs,fixed_score(labels.index("688.zero")),draws))}}
    for name in NOMINEES:
        mine = labels.index(name)
        own = fixed_score(mine)
        rows = result[name] = {}
        for j in sorted(fixed):
            if j==mine:
                continue
            row = differences(own,fixed_score(j),draws)
            rows[labels[j]] = dict(model=name,comparison=labels[j],winner=labels[j],rivals=1,**row)
        rows["reference"] = dict(model=name,comparison="reference",winner="reference",rivals=1,
                                 **differences(own,obs,draws))
        for key,ids in groups[name].items():
            winner = winners[name,key]
            rival = minima[name,key]
            omit = ids[omissions[:,ids].argmin(1)]
            row = dict(model=name,comparison=key,winner=labels[winner],rivals=len(ids),
                       retained=retained[name,key],omission_winners=[labels[i] for i in omit],
                       **differences(own,rival,draws))
            if key in old.LEAD and row["gain"]>0:
                row["search"] = search(rival[-draws:]-own[-draws:])
            rows[key] = row
    return result


def repeat(rows):
    return any(row["gain"]>0 for name in NOMINEES
               for key,row in rows.get(name,{}).items() if key in old.LEAD)


def decide(runs,sizes=(16384,65536)):
    first = str(sizes[0])
    assert first in runs
    expected = list(map(str,sizes)) if repeat(runs[first]) else [first]
    assert list(runs)==expected
    result = {level:{} for level in LEVELS}
    for model in runs[first]:
        shared = set.intersection(*(set(report[model]) for report in runs.values()))
        for level in LEVELS:
            flags = result[level][model] = {}
            for key in shared:
                good = True
                for size,report in runs.items():
                    row = report[model][key]
                    assert row["draws"]==int(size) and len(row["omissions"])
                    good &= min(row["gain"],row["lower_"+level],*row["omissions"])>0
                flags[key] = bool(good)
    return result


def joint(task,checks):
    assert set(checks)==set(old.panels(task))
    return {scale:{model:all(checks[site+"_"+scale]["all"][DECISION][model][field]
                            for site in old.INDEPENDENT[task] for field in old.LEAD)
                   for model in NOMINEES} for scale in ("primary","sensitivity")}


def serial_bounds(values,n,names,groups):
    return {model+"/"+field:old.bound(values[:,groups[model][field]]-values[:,names.index(model),None],n,ALPHA)
            for model in NOMINEES for field in old.LEAD}


def endpoint(y,p,ref,sums,n,reference,names,terms,groups,sizes):
    runs = {}
    for draws in sizes:
        rows = replay(names,groups,sums,n,reference,draws)
        runs[str(draws)] = rows
        if not repeat(rows):
            break
    order = old.rank(sums.sum(0)/n.sum())
    selected = set(range(len(p)))
    for model in NOMINEES:
        selected.update(names.index(rows[model][key]["winner"]) for key in groups[model])
    measured = {"reference":old.metrics(y,ref)}
    for j in sorted(selected):
        a,b,w = terms[j]
        entry = old.metrics(y,w*p[a]+(1.-w)*p[b])
        assert abs(entry["mae"]-sums[:,j].sum()/n.sum())<1.e-9
        measured[names[j]] = dict(entry,rank=int(order[j]))
    return dict(metrics=measured,runs=runs,decisions=decide(runs,sizes)),order


def synthetic():
    """End-to-end invented observations. Check all ranks against explicit mixed losses."""
    names,terms = old.field(METHODS)
    groups = rosters(names,terms)
    rng = np.random.default_rng(824)
    comparisons,ranked,intervals = 0,0,0
    cases = {}
    for r,q in ((2,.1),(3,1.)):
        chrom = np.repeat(list("12345678"),3)
        axis = dict(chromosome=chrom,groups=old.split(chrom),common=np.arange(24))
        raw = rng.integers(1,100,size=(24,2,2,r)).astype(float)
        raw[0] = 0.
        refs = [dict(axis,pair=raw[:,0,:,j].copy()) for j in range(r)]
        y,ref = old.targets(raw,axis["groups"],q)
        p = rng.normal(size=(179,24,r))
        p[:115] = p[:115,:,:1]
        p[METHODS.index("688.zero")] = 0.
        # Deliberately perfect artificial forecast to exercise the larger resampling pass.
        p[171] = y
        p[157],p[158] = p[149]*.5,(p[149]+p[156])*.5
        p[168:171] = p[159:168].reshape(3,3,len(y),r).mean(1)
        controls = dict(axis,labels=METHODS[:149],predictions=p[:149])
        new = dict(axis,labels=METHODS[149:159],predictions=p[149:159])
        matched = dict(axis,labels=ATLAS,predictions=p[159:171])
        additional = dict(axis,labels=EXTRA,predictions=p[171:])
        assert np.array_equal(extend(old.bank(refs,controls,new,chrom,24,8),matched,additional)["predictions"],p)
        old.recover(dict(raw=raw,common=axis["common"]),refs)
        stats = old.totals(p,y,ref,chrom,terms)
        n = stats["counts"]
        # Explicit per-gene loss without chromosome grouping, only on tiny fixtures.
        direct = np.stack([abs(y-(w*p[a]+(1-w)*p[b])).mean(0) for a,b,w in terms])
        old.close(stats["rotation_points"],direct.T)
        for tag,idx in old.endpoints(r).items():
            sums = stats["rotation_sums"][list(idx)].mean(0)
            reference = stats["reference"][list(idx)].mean(0)
            record,order = endpoint(y[:,idx],p[:,:,idx],ref[:,idx],sums,n,reference,names,terms,groups,(32,64))
            points = sums.sum(0)/n.sum()
            old.close(points,direct[:,idx].mean(1))
            independent = sorted(range(len(names)),key=points.__getitem__)
            assert np.array_equal(order[independent],np.arange(1,len(order)+1))
            assert record["metrics"][NOMINEES[2]]["rank"]==1 and list(record["runs"])==["32","64"]
            for size,rows in record["runs"].items():
                comparisons += sum(map(len,rows.values()))
                # Recompute every lead interval without using the pruning or interpolation helpers.
                samples = np.random.default_rng(old.SEED).integers(len(n),size=(int(size),len(n)))
                true_cost = np.stack([sums[ids].sum(0)/n[ids].sum() for ids in samples])
                for model in NOMINEES:
                    for contest in old.LEAD:
                        row = rows[model][contest]
                        margin = true_cost[:,groups[model][contest]].min(1)-true_cost[:,names.index(model)]
                        for level,alpha in zip(LEVELS,(.025,.0125,.00625,.003125,TAIL),strict=True):
                            old.close([row["lower_"+level],row["upper_"+level]],np.quantile(margin,[alpha,1-alpha]))
                            intervals += 1
            cases[str(r)+"/"+tag] = dict(metrics=len(record["metrics"]),schedules=list(record["runs"]))
            ranked += len(order)
    return dict(study=824,synthetic=True,labels=len(names),ranks_checked=ranked,
                comparisons=comparisons,intervals_checked=intervals,endpoints=cases)


SUPPLEMENTS = {"transfer_controls":"7e4a66b98b10e7828e8015d18fae564bc3e629e847294012bf3ba3c48fc85a4b",
               "transfer_model":"3144559af70ec8fd0fdb62137ac1263c4c9e1e5630a54cd7fec372ac3442f93c"}
LOCKS = {**old.LOCKS,**SUPPLEMENTS}
ASSESSMENT = "dd3735effdc166800dd7b531af28ac7682be068257cd975b3b2f6540ac1abf50"
REVIEW820 = "0780173aba93d8e94816f0dd4622980137ea20849e127e0e677eb6c9f6dded04"


def procedures(review,assessment):
    assert ASSESSMENT==assessment
    assert set(old.frozen(HERE,review))==set(CODE)
    old.auth(HERE/"plan.md",PLAN)
    old.auth(old.REPO/CODE[3],PREVIOUS)
    old.frozen(BASE/(PREFIX+"assessment"),assessment)
    old.auth(BASE/(PREFIX+"assessment")/"plan.md",SCORE_PLAN)
    programs = old.procedures(REVIEW820,old.ASSESSMENT)
    for name,pin in SUPPLEMENTS.items():
        programs[name] = old.frozen(BASE/(PREFIX+name.removeprefix("transfer_")),pin)
    return programs


def verify_weights(weights):
    """Check weight hashes without deserializing any tensor or executing model code."""
    assert set(weights)=={"primary","sensitivity"}
    for scale,pin in weights.items():
        root = BASE/(PREFIX+"model")/"weights"/scale
        record = old.read(root/"weights.json",pin)
        assert set(record)=={mode+".pt" for mode in ("full","no_atlas","no_sequence","assay","permuted","unscaled")}
        old.inventory(root,record)


def releases(records,programs):
    base = {task:{k:v for k,v in pins.items() if k not in SUPPLEMENTS} for task,pins in records.items()}
    old.registry(base)
    joint = {}
    weights = None
    for task,pins in records.items():
        assert set(pins)=={"acquisition",*LOCKS}
        ledger = old.release(task,base[task],programs)
        for tag,study,labels in (("transfer_controls",821,ATLAS),("transfer_model",822,EXTRA)):
            pin = pins[tag]
            assert isinstance(pin,str) and len(pin)==64 and set(pin)<=set("0123456789abcdef")
            folder = BASE/(PREFIX+tag.removeprefix("transfer_"))/task/"predictions"
            report = old.read(folder/"issued.json",pin)
            assert report["study"]==study and report["experiment"]==task and report["synthetic"] is False
            assert report["inputs"]==pins["inputs"] and report["lock"]==LOCKS[tag]
            assert report["code"]==programs[tag] and report["methods"]==labels
            assert set(report["files"])=={key+"/forecasts.npz" for key in old.panels(task)}
            old.inventory(folder,report["files"])
            ledger[tag] = folder,report["files"]
            if study==822:
                if weights is None:
                    weights = report["weights"]
                    verify_weights(weights)
                assert weights==report["weights"]
        joint[task] = ledger
    return joint


def forecast(task,key,ledger,atlas):
    original = old.forecast(task,key,ledger,atlas)
    matched,extra = [old.archive(ledger[k],key+"/forecasts.npz") for k in SUPPLEMENTS]
    return extend(original,matched,extra)


def prepare(task,records,programs,atlas):
    ledgers = releases(records,programs)
    for pair,ledger in ledgers.items():
        axis,external = None,None
        for key in old.panels(pair):
            old.gate()
            packet = forecast(pair,key,ledger,atlas)
            if axis is None:
                axis = packet["common"]
                external = packet["predictions"][:115,:,0].copy()
            assert np.array_equal(packet["common"],axis)
            assert np.array_equal(packet["predictions"][:115,:,0],external)
            del packet
    source = old.acquisition(task,records[task])
    current = ledgers[task]
    observed = {}
    for site,r in old.SITES[task].items():
        refs = [old.archive(current["inputs"],f"{site}_{j}.npz") for j in range(r)]
        original = old.archive(source,site+".npz")
        old.recover(original,refs)
        observed[site] = original["raw"]
    return current,observed


def panel(packet,raw,q,report,file,names,terms,groups,sizes=(16384,65536)):
    y,ref = old.targets(raw,packet["groups"],q)
    p = packet["predictions"]
    expected = old.endpoints(p.shape[2])
    assert set(report)==set(expected)|{"totals","chromosomes","genes","q","serial"}
    assert report["q"]==q and report["genes"]==len(y)
    rebuilt = old.totals(p,y,ref,packet["chromosome"],terms)
    assert report["chromosomes"]==rebuilt["chromosomes"].tolist()
    with np.load(old.auth(file,report["totals"]),allow_pickle=False) as f:
        assert set(f.files)==set(rebuilt)|{label+"_rank" for label in expected}
        saved = {k:f[k] for k in rebuilt}
        ranks = {k:f[k+"_rank"] for k in expected}
    # Rebuild every loss first. Preserve archived summation precision for ordinal ties.
    gap = old.close(rebuilt,saved)
    del rebuilt
    n = saved["counts"]
    serial = serial_bounds(saved["sums"],n,names,groups)
    gap = max(gap,old.close(serial,report["serial"]))
    summary = dict(genes=len(y),chromosomes=len(n),checked_rows=0,ranks_checked=0,metrics_checked=0)
    decisions,cache = {},{}
    for label,idx in expected.items():
        old.gate()
        if idx not in cache:
            sums = saved["rotation_sums"][list(idx)].mean(0)
            reference = saved["reference"][list(idx)].mean(0)
            cache[idx] = endpoint(y[:,idx],p[:,:,idx],ref[:,idx],sums,n,reference,names,terms,groups,sizes)
        result,order = cache[idx]
        assert ranks[label].dtype.kind in "iu" and np.array_equal(order,ranks[label])
        gap = max(gap,old.close(result,report[label]))
        runs = result["runs"]
        summary["checked_rows"] += sum(len(items) for record in runs.values() for items in record.values())
        summary["ranks_checked"] += len(order)
        summary["metrics_checked"] += len(result["metrics"])
        decisions[label] = result["decisions"]
        summary[label] = {m:dict(rank=int(order[names.index(m)]),
            leads={k:{size:{field:items[m][k][field] for field in
                   ("winner","loss","rival_loss","gain","gain_pct","lower_99_583333","upper_99_583333")} for size,items in runs.items()}
                   for k in old.LEAD}) for m in NOMINEES}
    return decisions,dict(summary,max_difference=gap)


def check(review,task,records,assessment,score):
    assert __debug__ and task in old.SITES
    programs = procedures(review,assessment)
    metadata = BASE/"2026-12-18-systems-atlas/issued/metadata.npz"
    with np.load(old.auth(metadata,old.ATLAS),allow_pickle=False) as f:
        atlas = f["chromosome"]
    assert len(atlas)==19301
    ledger,observed = prepare(task,records,programs,atlas)
    source = BASE/(PREFIX+"assessment")/task/"scores"
    with gzip.open(old.auth(source/"comparisons.json.gz",score),"rt") as stream:
        report = json.load(stream)
    names,terms = old.field(METHODS)
    groups = rosters(names,terms)
    signature = dict(study=823,plan=SCORE_PLAN,experiment=task,registry=records,lock=assessment,
                     locks=LOCKS,nominees=list(NOMINEES),names=METHODS,labels=names,seed=old.SEED,
                     decision_level=DECISION,tail=TAIL)
    assert all(report[k]==value for k,value in signature.items())
    assert set(report["panels"])==set(old.panels(task))
    old.close(groups,report["groups"])
    inference,verified = {},{}
    for key,(site,q) in old.panels(task).items():
        old.gate()
        packet = forecast(task,key,ledger,atlas)
        inference[key],verified[key] = panel(packet,observed[site],q,report["panels"][key],source/(key+".npz"),
                                             names,terms,groups)
        print("Verified",key,verified[key]["ranks_checked"],flush=True)
        del packet
    decisions = joint(task,inference)
    assert decisions==report["decisions"] and programs==procedures(review,assessment)
    total = {field:sum(record[field] for record in verified.values())
             for field in ("checked_rows","ranks_checked","metrics_checked")}
    return dict(study=824,experiment=task,registry=records,assessment=score,review=review,lock=assessment,
                field=len(names),control_pairs=sum(old.SITES[task].values()),panels=verified,
                decisions=decisions,independent=True,**total)


def combine(review,drug,state):
    paired = {task:old.read(HERE/(task+".json"),pin) for task,pin in (("drug",drug),("state",state))}
    for task,record in paired.items():
        assert record["study"]==824 and record["review"]==review and record["experiment"]==task
    assert paired["drug"]["registry"]==paired["state"]["registry"]
    decisions = {task:record["decisions"] for task,record in paired.items()}
    simultaneous = {scale:{m:all(item[scale][m] for item in decisions.values()) for m in NOMINEES}
                    for scale in ("primary","sensitivity")}
    return dict(study=824,review=review,pairs={"drug":drug,"state":state},decisions=decisions,
                simultaneous=simultaneous)


def main(args):
    if not __debug__:
        raise ValueError("Assertions are required")
    if args==["synthetic"]:
        print(json.dumps(synthetic(),indent=2,sort_keys=True,allow_nan=False))
        return
    review,task,*pins = args
    if task=="both":
        old.frozen(HERE,review)
        record = combine(review,*pins)
        filename = "verification.json"
    else:
        registry_json,assessment,score = pins
        record = check(review,task,json.loads(registry_json),assessment,score)
        filename = task+".json"
    path = HERE/filename
    with path.open("x") as stream:
        print(json.dumps(record,indent=2,sort_keys=True,allow_nan=False),file=stream)
    print(hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    main(sys.argv[1:])
