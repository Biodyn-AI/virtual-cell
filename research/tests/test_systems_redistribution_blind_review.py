"""Study 820. Synthetic arrays and signed toy files only."""
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import systems_redistribution_blind_review as v


@pytest.mark.parametrize("r",[2,3])
@pytest.mark.parametrize("q",[.1,1.])
def test_hidden_outcomes_and_medians(r,q):
    groups=np.arange(20)%4
    raw=np.ones((20,2,2,r))
    raw[0,1,1,0]=9.
    raw[4,0,1,0]=123.
    raw[5,0,1,1]=0.
    y,ref=v.targets(raw,groups,q)
    shift=np.log2(1+9/q)-np.log2(1+1/q)
    assert y[0,0]==0. and abs(ref[0,0]-shift)<1.e-14
    np.testing.assert_allclose(y[0,1:],shift/(r-1))
    for j in range(r):
        modified=raw.copy()
        modified[groups==0,:,:,j]+=100.
        np.testing.assert_array_equal(v.targets(modified,groups,q)[0][0,j],y[0,j])
        modified[4]+=100.
        np.testing.assert_array_equal(v.targets(modified,groups,q)[0][0,j],y[0,j])


def test_roster_enumeration():
    names,terms=v.field(v.METHODS)
    assert len(names)==len(set(names))==len(terms)==37842
    assert (names.index(v.PRIMARY),names.index(v.SECONDARY))==(149,157)
    for model,entries in v.rosters(names,terms).items():
        assert {k:len(ids) for k,ids in entries.items()}==dict(unrestricted=37841,field=37367,
                own_pairs=474,singles=158,pairs=37683,controls=149+3*149*148//2,
                external=115+3*115*114//2,matched=35)
        assert sorted([*entries["field"],*entries["own_pairs"]])==list(entries["unrestricted"])
        assert all(names.index(model) not in terms[i][:2] for i in entries["field"])
        assert all(terms[i][1]<149 for i in entries["controls"])
        assert all(terms[i][1]<115 for i in entries["external"])


def test_ties_metrics_and_zero_targets():
    x=np.array([0.,-2.,1.,1.,0.])
    y=np.array([0.,-1.,2.,-3.,0.])
    np.testing.assert_array_equal(v.rank(x),[2,1,4,5,3])
    np.testing.assert_array_equal(v.average_rank(x),[2.5,1.,4.5,4.5,2.5])
    row=v.metrics(x,y)
    assert row["observations"]==5 and row["mae"]==1.2 and row["mse"]==3.6 and row["bias"]==-.4
    assert row["sign_agreement"]==.8 and row["sign_nonzero"]==2/3
    assert row["pearson"]==pytest.approx(np.corrcoef(x,y)[0,1])
    assert row["spearman"]==pytest.approx(np.corrcoef([2.5,1.,4.5,4.5,2.5],[3.5,2.,5.,1.,3.5])[0,1])
    z=v.metrics(np.zeros(5),np.zeros(5))
    assert z["pearson"] is None and z["spearman"] is None and z["sign_nonzero"] is None
    assert z["sign_agreement"]==1.


def fake(r):
    chrom=np.repeat(list("12345678"),4)
    n=len(chrom)
    axis=dict(chromosome=chrom,groups=v.split(chrom),common=np.arange(n))
    count=np.arange(n*4*r,dtype=float).reshape(n,2,2,r)
    refs=[dict(axis,pair=count[:,0,:,j].copy()) for j in range(r)]
    p=np.random.default_rng(20261218).normal(size=(159,n,r))
    p[:115]=p[:115,:,:1]
    p[v.METHODS.index("688.zero")]=0
    p[157]=p[149]/2
    p[158]=(p[149]+p[156])/2
    old=dict(axis,labels=v.METHODS[:149],predictions=p[:149])
    new=dict(axis,labels=v.METHODS[149:],predictions=p[149:])
    return refs,old,new,dict(raw=count,common=axis["common"]),chrom


@pytest.mark.parametrize("r",[2,3])
@pytest.mark.parametrize("which",["none","extra","negative","target","swapped","different_axis","group",
                        "order","zero","constant","shrink","joint","infinite","wrong_index","changed_pair"])
def test_verify_every_control_before_scoring(r,which):
    refs,old,new,acquired,chrom=fake(r)
    if which=="none":
        bank=v.bank(refs,old,new,chrom,min_rows=32,min_groups=8)
        assert bank["predictions"].shape==(159,32,r)
        acquired["raw"][:,1]+=50.
        v.recover(acquired,refs)
        return
    if which=="extra":
        refs[-1]["hidden"]=acquired["raw"]
    if which=="negative":
        refs[0]["pair"][0,0]=-1
    if which=="target":
        refs[0]["pair"]=acquired["raw"][:,1,:,0]
    if which=="swapped":
        refs.reverse()
    if which=="different_axis":
        refs[-1]["common"]=refs[-1]["common"][::-1]
    if which=="group":
        new["groups"]=np.roll(new["groups"],1)
    if which=="order":
        old["labels"]=old["labels"][::-1]
    if which=="zero":
        old["predictions"][v.METHODS.index("688.zero")]+=1.
    if which=="constant":
        old["predictions"][2,2,1]+=1.
    if which=="shrink":
        new["predictions"][8,0,0]+=1.
    if which=="joint":
        new["predictions"][9,0,0]+=1.
    if which=="infinite":
        old["predictions"][116,1,1]=np.inf
    if which=="wrong_index":
        acquired["common"]=acquired["common"][::-1]
    if which=="changed_pair":
        acquired["raw"][0,0,1,-1]+=1
    with pytest.raises(AssertionError):
        v.bank(refs,old,new,chrom,min_rows=32,min_groups=8)
        v.recover(acquired,refs)


def test_register_both_tasks_and_no_traversal(tmp_path):
    pins={p:{k:"c"*64 for k in ("inputs","acquisition","controls","model")} for p in v.SITES}
    for pair in pins:
        pins[pair]["acquisition"]=v.SOURCES[pair][1]
    v.registry(pins)
    with pytest.raises(AssertionError):
        v.registry({"state":pins["state"]})
    for key in list(pins["drug"]):
        with pytest.raises(AssertionError):
            v.registry(dict(pins,drug=dict(pins["drug"],**{key:"z"*64})))
    file=tmp_path/"member"
    file.write_bytes(b"fixture")
    digest=sha256(file.read_bytes()).hexdigest()
    v.inventory(tmp_path,{"member":digest})
    with pytest.raises(AssertionError):
        v.inventory(tmp_path,{"../"+tmp_path.name+"/member":digest})
    with pytest.raises(AssertionError):
        v.inventory(tmp_path,{"member":"0"*64})


def test_mix_before_loss_and_each_endpoint():
    names,terms=v.field(["a","b"])
    for r in (2,3):
        y=np.arange(12*r,dtype=float).reshape(12,r)
        p=np.stack([y+1,y-1])
        chrom=np.repeat(list("X123"),3)
        table=v.totals(p,y,y,chrom,terms)
        assert not table["rotation_sums"][:,:,names.index("50%:a+b")].any()
        assert not table["reference"].any()
        for ep,idx in v.endpoints(r).items():
            expected=np.zeros(len(names))
            for j,(a,b,w) in enumerate(terms):
                e=np.abs(w*p[a]+(1-w)*p[b]-y)
                expected[j]=e[:,idx].mean()
                for k,c in enumerate(table["chromosomes"]):
                    np.testing.assert_allclose(table["omissions"][k,j],e[chrom!=c].mean())
            scores=table["rotation_sums"][list(idx)].mean(0).sum(0)/len(y)
            np.testing.assert_allclose(scores,expected)
            assert v.rank(scores)[names.index("50%:a+b")]==1


def test_reselected_draws_fixed_contrasts_and_intervals():
    names,terms=v.field(["688.zero",*v.CANDIDATES,"x","y"])
    costs=np.random.default_rng(91).uniform(.1,7.,(7,len(names)))
    n=np.arange(1,8)
    ref=n.astype(float)
    groups={}
    for m in v.CANDIDATES:
        slot=names.index(m)
        groups[m]={"unrestricted":np.delete(np.arange(len(names)),slot),
                   "field":np.array([j for j,t in enumerate(terms) if slot not in t[:2]])}
    costs[:,names.index(v.PRIMARY)]=.5
    draws=2048
    rows=v.replay(names,groups,costs,n,ref,draws)
    sampled=np.random.default_rng(689).integers(len(n),size=(draws,len(n)))
    matrix=costs[sampled].sum(1)/n[sampled].sum(1)[:,None]
    for model,comparisons in groups.items():
        assert rows[model]["reference"]["rivals"]==1
        for key,ids in comparisons.items():
            row=rows[model][key]
            winner=ids[costs[:,ids].sum(0).argmin()]
            assert row["winner"]==names[winner]
            assert names[winner] in rows[model]
            rival=matrix[:,ids].min(1)
            delta=rival-matrix[:,names.index(model)]
            for suffix,col in (("",delta),("_pct",100*delta/rival)):
                for label,p in zip(v.LEVELS,[.025,.0125,.00625,.003125],strict=True):
                    lo,hi=np.quantile(col,[p,1-p])
                    np.testing.assert_allclose([row["lower"+suffix+"_"+label],row["upper"+suffix+"_"+label]],
                                               [lo,hi],atol=1.e-11,rtol=0.)
            for i in range(len(n)):
                expected=np.delete(costs[:,ids],i,axis=0).sum(0).argmin()
                assert row["omission_winners"][i]==names[ids[expected]]
    assert rows[v.PRIMARY]["field"]["search"]["lower"]["37842"] is None
    assert v.repeat(rows)
    assert rows["reference"]["688.zero"]["model"]=="reference"


def test_serial_undefined_and_strict_thresholds():
    assert v.bound(np.full((4,2),2.),np.full(4,4),v.ALPHA)["lower"]==.5
    z=v.differences(np.zeros(45),np.zeros(45),40)
    assert z["undefined"]==40 and z["lower_pct_99_375"] is None
    good=dict(gain=.1,omissions=[.01,.1],lower_95=.01,lower_97_5=.01,lower_98_75=.001,lower_99_375=-.001)
    both={str(n):{v.PRIMARY:{"field":dict(good,draws=n)}} for n in (16384,65536)}
    flags=v.decide(both)
    assert flags["98_75"][v.PRIMARY]["field"] and not flags["99_375"][v.PRIMARY]["field"]
    both["65536"][v.PRIMARY]["field"]["omissions"]=[0.,.01]
    assert not v.decide(both)["98_75"][v.PRIMARY]["field"]
    with pytest.raises(AssertionError):
        v.decide({"16384":both["16384"]})


def test_joint_requires_both_laboratories_and_keeps_montreal_d_separate():
    def flags():
        return {level:{a:{b:True for b in v.LEAD} for a in v.CANDIDATES} for level in v.LEVELS}
    checks={p:{"all":flags()} for p in v.panels("drug")}
    checks["MontrealD_primary"]["all"]["98_75"][v.PRIMARY]["field"]=False
    assert v.joint("drug",checks)["primary"]["primary"]
    checks["MontrealC_primary"]["all"]["98_75"][v.PRIMARY]["field"]=False
    assert not v.joint("drug",checks)["primary"]["primary"]
    assert v.joint("drug",checks)["sensitivity"]["primary"]
    with pytest.raises(AssertionError):
        del checks["MontrealD_primary"]
        v.joint("drug",checks)


def test_manufactured_full_field():
    note=v.synthetic()
    assert note["study"]==820 and note["synthetic"] and note["labels"]==37842
    assert note["ranks_checked"]==12*37842 and note["intervals_checked"]>0
    assert json.loads(json.dumps(note,allow_nan=False))==note


def dump(path,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix==".json":
        path.write_text(json.dumps(fields))
    else:
        np.savez(path,**fields)
    return sha256(path.read_bytes()).hexdigest()


def manufacture(tmp_path,monkeypatch):
    monkeypatch.setattr(v,"BASE",tmp_path)
    monkeypatch.setattr(v,"gate",lambda:None)
    strict=v.bank
    monkeypatch.setattr(v,"bank",lambda refs,c,m,atlas:strict(refs,c,m,atlas,32,8))
    supplied,programs={},{}
    for task,sites in v.SITES.items():
        root=tmp_path/("2026-12-18-systems-redistribution-external-"+task)
        raw_files={}
        panels={}
        for site,r in sites.items():
            refs,old,new,raw,chrom=fake(r)
            old["predictions"][:115]=0.
            panels[site]=refs,old,new
            raw_files[site+".npz"]=dump(root/"issued"/(site+".npz"),raw)
        lock=root/"frozen.sha256"
        lock.write_text("test freeze")
        pin=sha256(lock.read_bytes()).hexdigest()
        number=v.SOURCES[task][0]
        record=dict(synthetic=False,files=raw_files,lock=pin,study=number,locks=v.EXTERNAL)
        acq=dump(root/"issued/issued.json",record)
        monkeypatch.setitem(v.SOURCES,task,(number,acq,pin))
        pins=supplied[task]={"acquisition":acq}
        for j,kind in enumerate(("inputs","controls","model")):
            folder=tmp_path/(v.PREFIX+kind)/task/("issued" if j==0 else "predictions")
            programs[kind]={"code":"pin"}
            info=dict(code=programs[kind],study=816+j,experiment=task,synthetic=False,lock=v.LOCKS[kind])
            files={}
            if j:
                info.update(methods=v.METHODS[:149] if j==1 else v.METHODS[149:],inputs=pins["inputs"])
                for key,(site,q) in v.panels(task).items():
                    name=key+"/forecasts.npz"
                    files[name]=dump(folder/name,panels[site][j])
            else:
                info.update(acquisition=acq,sites=sites)
                for site,r in sites.items():
                    for i in range(r):
                        name=f"{site}_{i}.npz"
                        files[name]=dump(folder/name,panels[site][0][i])
            pins[kind]=dump(folder/"issued.json",dict(info,files=files))
    return supplied,programs,chrom


def test_all_blind_inputs_and_forecasts_before_counts(tmp_path,monkeypatch):
    records,programs,atlas=manufacture(tmp_path,monkeypatch)
    ledger,assays=v.prepare("drug",records,programs,atlas)
    assert set(assays)==set(v.SITES["drug"]) and set(ledger)==set(v.LOCKS)
    assert np.array_equal(assays["NYU"],fake(2)[3]["raw"])
    changed=tmp_path/(v.PREFIX+"model")/"state/predictions/Leuven_sensitivity/forecasts.npz"
    changed.write_bytes(b"wrong")
    monkeypatch.setattr(v,"acquisition",lambda *a:pytest.fail("Observed count packet accessed before all freezes"))
    with pytest.raises(AssertionError):
        v.prepare("drug",records,programs,atlas)


def test_tampered_pair_rejected_even_when_resigned(tmp_path,monkeypatch):
    records,programs,atlas=manufacture(tmp_path,monkeypatch)
    home=tmp_path/(v.PREFIX+"inputs")/"state/issued"
    path=home/"issued.json"
    item=json.loads(path.read_bytes())
    # A consistently resigned file can still reference the wrong control index.
    item["files"]["Leuven_2.npz"]=dump(home/"Leuven_2.npz",fake(3)[0][1])
    records["state"]["inputs"]=dump(path,item)
    for name in ("controls","model"):
        path=tmp_path/(v.PREFIX+name)/"state/predictions/issued.json"
        note=json.loads(path.read_bytes())
        records["state"][name]=dump(path,dict(note,inputs=records["state"]["inputs"]))
    with pytest.raises(AssertionError):
        v.prepare("state",records,programs,atlas)


def test_frozen_sources_and_alias_conflicts(tmp_path,monkeypatch):
    monkeypatch.setattr(v,"REPO",tmp_path)
    source=tmp_path/"code"
    source.write_bytes(b"abc")
    programs={"code":sha256(b"abc").hexdigest()}
    manifest=tmp_path/"frozen.sha256"
    program=dump(tmp_path/"program.json",programs)
    (tmp_path/"plan.md").write_bytes(b"plan")
    body=f"{program}  ./program.json\n"+sha256(b"plan").hexdigest()+"  plan.md\n"
    manifest.write_text(body)
    assert v.frozen(tmp_path,sha256(manifest.read_bytes()).hexdigest())==programs
    manifest.write_text(body+body)
    with pytest.raises(AssertionError):
        v.frozen(tmp_path,sha256(manifest.read_bytes()).hexdigest())
    manifest.write_text(body)
    source.write_bytes(b"changed")
    with pytest.raises(AssertionError):
        v.frozen(tmp_path,sha256(manifest.read_bytes()).hexdigest())


@pytest.mark.parametrize("damage",["none","rank","chromosome","metric","interval","decision","alias","drop"])
def test_verify_every_endpoint_and_saved_rank(tmp_path,damage):
    refs,old,new,acquired,chrom=fake(2)
    raw=acquired["raw"]
    y,ref=v.targets(raw,refs[0]["groups"],1.)
    packet=v.bank(refs,old,new,chrom,32,8)
    names,terms=v.field(["688.zero",*v.CANDIDATES,"other"])
    packet["predictions"]=p=packet["predictions"][[v.METHODS.index("688.zero"),149,157,154]]
    groups={key:{"unrestricted":np.delete(np.arange(len(names)),names.index(key)),
                 "field":np.array([j for j,t in enumerate(terms) if names.index(key) not in t[:2]])}
            for key in v.CANDIDATES}
    stats=v.totals(p,y,ref,chrom,terms)
    n=stats["counts"]
    report=dict(q=1.,genes=len(y),chromosomes=sorted(set(chrom)),
                serial=v.serial_bounds(stats["sums"],n,names,groups))
    for label,idx in v.endpoints(2).items():
        sums=stats["rotation_sums"][list(idx)].mean(0)
        ref_sum=stats["reference"][list(idx)].mean(0)
        report[label],stats[label+"_rank"]=v.endpoint(y[:,idx],p[:,:,idx],ref[:,idx],sums,n,ref_sum,
                                                      names,terms,groups,(32,64))
    if damage=="rank":
        stats["drop2_rank"][0]+=1
    if damage=="chromosome":
        stats["rotation_sums"][0,0,1]+=.01
    if damage=="metric":
        report["omit2"]["metrics"]["reference"]["spearman"]=2.
    if damage=="interval":
        report["all"]["runs"]["32"][v.PRIMARY]["field"]["upper_pct_99_375"]=10**4
    if damage=="decision":
        check=report["all"]["decisions"]["98_75"][v.PRIMARY]
        check["field"]=not check["field"]
    if damage=="alias":
        report["drop1"]=report["omit1"]
    if damage=="drop":
        del report["drop1"]
    path=tmp_path/"saved.npz"
    report["totals"]=dump(path,stats)
    if damage=="none":
        decisions,summary=v.panel(packet,raw,1.,report,path,names,terms,groups,(32,64))
        assert set(decisions)==set(v.endpoints(2)) and summary["ranks_checked"]==5*len(names)
        assert summary["max_difference"]<1.e-9 and summary["checked_rows"]>0
    else:
        with pytest.raises(AssertionError):
            v.panel(packet,raw,1.,report,path,names,terms,groups,(32,64))


def test_both_paired_decisions_are_necessary(tmp_path,monkeypatch):
    monkeypatch.setattr(v,"HERE",tmp_path)
    pins=[]
    for pair in v.SITES:
        report=dict(study=820,experiment=pair,review="lock",registry={"same":True},
                    decisions={scale:{"simultaneous":scale=="primary" or pair=="drug"}
                               for scale in ("primary","sensitivity")})
        pins.append(dump(tmp_path/(pair+".json"),report))
    combined=v.combine("lock",*pins)
    assert combined["simultaneous"]=={"primary":True,"sensitivity":False}
    with pytest.raises(AssertionError):
        v.combine("lock",*reversed(pins))
