"""Study 824. No real controls, assay packets, trained estimates or scores."""
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import systems_redistribution_transfer_review as review


def test_full_rosters():
    names,terms=review.old.field(review.METHODS)
    assert len(set(names))==len(names)==len(terms)==47972
    assert [names.index(name) for name in review.NOMINEES]==[149,157,171]
    for model,fields in review.rosters(names,terms).items():
        assert {k:len(ids) for k,ids in fields.items()}==dict(unrestricted=47971,field=47437,
            own_pairs=534,singles=178,pairs=47793,external=19780,controls=33227,earlier_matched=35,
            previous=37842-int(model!="transfer_reliability"),matched=210,matched_single=12)
        assert sorted([*fields["field"],*fields["own_pairs"]])==list(fields["unrestricted"])
        assert all(names.index(model) not in terms[i][:2] for i in fields["field"])
        assert all(159<=terms[i][0]<=terms[i][1]<171 for i in fields["matched"])
        assert set(fields["matched_single"])==set(range(159,171))


def fake(r):
    chrom=np.repeat(list("12345678"),4)
    n=len(chrom)
    axis=dict(chromosome=chrom,groups=review.old.split(chrom),common=np.arange(n))
    count=np.arange(n*4*r,dtype=float).reshape(n,2,2,r)
    refs=[dict(axis,pair=count[:,0,:,j].copy()) for j in range(r)]
    p=np.random.default_rng(20261218).normal(size=(179,n,r))
    p[:115]=0.
    p[157]=p[149]/2
    p[158]=(p[149]+p[156])/2
    p[168:171]=p[159:168].reshape(3,3,n,r).mean(1)
    parts=[dict(axis,labels=review.METHODS[i:j],predictions=p[i:j]) for i,j in
           ((0,149),(149,159),(159,171),(171,179))]
    return refs,parts,dict(raw=count,common=axis["common"]),chrom


@pytest.mark.parametrize("r",[2,3])
@pytest.mark.parametrize("defect",["none","reversed","label","shape","mean","hidden","supplement","axis","count"])
def test_additions_and_visible_pairs(r,defect):
    refs,parts,source,chrom=fake(r)
    if defect=="reversed":
        parts[3]["labels"]=parts[3]["labels"][::-1]
    if defect=="label":
        parts[2]["labels"][2]="unknown"
    if defect=="shape":
        parts[2]["predictions"]=parts[2]["predictions"][:,:,:1]
    if defect=="mean":
        parts[2]["predictions"][10,0,1]+=.001
    if defect=="hidden":
        refs[-1]["extra"]=source["raw"]
    if defect=="supplement":
        parts[3]["predictions"][0,0,0]=np.inf
    if defect=="axis":
        parts[3]["common"]=parts[3]["common"][::-1]
    if defect=="count":
        refs[1]["pair"]=source["raw"][:,1,:,1]
    def run():
        original=review.old.bank(refs,*parts[:2],chrom,32,8)
        out=review.extend(original,*parts[2:])
        review.old.recover(source,refs)
        return out
    if defect=="none":
        result=run()
        assert result["predictions"].shape==(179,32,r)
        np.testing.assert_array_equal(result["predictions"],np.concatenate([p["predictions"] for p in parts]))
    else:
        with pytest.raises(AssertionError):
            run()


def test_reselected_all_five_levels_signed_and_undefined():
    names,terms=review.old.field(["688.zero",*review.NOMINEES,"A","B","C"])
    n=np.array([3,5,7,9,10])
    costs=np.random.default_rng(822).uniform(.2,8.,(5,len(names)))
    costs[:,names.index("transfer_reliability")]=.2
    groups={model:{"unrestricted":np.delete(np.arange(len(names)),names.index(model)),
                   "field":np.array([j for j,t in enumerate(terms) if names.index(model) not in t[:2]])}
            for model in review.NOMINEES}
    draws=2048
    rows=review.replay(names,groups,costs,n,n,draws)
    sampled=np.random.default_rng(689).integers(len(n),size=(draws,len(n)))
    matrix=costs[sampled].sum(1)/n[sampled].sum(1)[:,None]
    for model,fields in groups.items():
        assert rows[model]["reference"]["rivals"]==1
        for key,ids in fields.items():
            row=rows[model][key]
            winner=ids[costs[:,ids].sum(0).argmin()]
            assert rows[model][names[winner]]["rivals"]==1
            assert row["winner"]==names[winner]
            rival=matrix[:,ids].min(1)
            gain=rival-matrix[:,names.index(model)]
            for suffix,col in (("",gain),("_pct",100*gain/rival)):
                for label,p in zip(review.LEVELS,[.025,.0125,.00625,.003125,.05/24],strict=True):
                    expected=np.quantile(col,[p,1.-p])
                    np.testing.assert_allclose([row["lower"+suffix+"_"+label],row["upper"+suffix+"_"+label]],
                                               expected,atol=1.e-10,rtol=0.)
            for i in range(len(n)):
                expected=np.delete(costs[:,ids],i,axis=0).sum(0).argmin()
                assert row["omission_winners"][i]==names[ids[expected]]
    search=rows["transfer_reliability"]["field"]["search"]
    assert search["lower"]["47972"] is None and search["lower"]["2"] is not None
    assert rows["reference"]["688.zero"]["rivals"]==1 and review.repeat(rows)
    zero=review.differences(np.zeros(23),np.zeros(23),20)
    assert zero["undefined"]==20 and zero["upper_pct_99_583333"] is None


def test_final_level_and_registration_prevent_best_of_three():
    assert review.LEVELS[-1]=="99_583333" and review.ALPHA==.05/(823*824*12)
    model="transfer_reliability"
    good=dict(gain=.1,omissions=[.01,.1],lower_95=.01,lower_97_5=.01,lower_98_75=.001,
              lower_99_375=.0008,lower_99_583333=-.001)
    both={str(n):{model:{"field":dict(good,draws=n)}} for n in (16384,65536)}
    flags=review.decide(both)
    assert flags["99_375"][model]["field"] and not flags["99_583333"][model]["field"]
    with pytest.raises(AssertionError):
        review.decide({"16384":both["16384"]})
    def checks():
        return {review.LEVELS[-1]:{a:{b:True for b in review.old.LEAD} for a in review.NOMINEES}}
    panels={p:{"all":checks()} for p in review.old.panels("drug")}
    panels["MontrealD_primary"]["all"][review.LEVELS[-1]][model]["field"]=False
    assert all(review.joint("drug",panels)["primary"].values())
    panels["MontrealC_primary"]["all"][review.LEVELS[-1]][model]["field"]=False
    assert review.joint("drug",panels)["primary"]==dict(transport_median=True,transport_shrunk=True,
                                                         transfer_reliability=False)
    assert all(review.joint("drug",panels)["sensitivity"].values())


def test_synthetic_competition():
    summary=review.synthetic()
    assert summary["study"]==824 and summary["synthetic"] and summary["labels"]==47972
    assert summary["ranks_checked"]==12*47972 and summary["intervals_checked"]==12*2*3*2*5
    assert json.loads(json.dumps(summary,allow_nan=False))==summary


def dump(path,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix==".json":
        path.write_text(json.dumps(fields))
    else:
        np.savez(path,**fields)
    return sha256(path.read_bytes()).hexdigest()


def simulation(tmp_path,monkeypatch):
    prior=review.old
    monkeypatch.setattr(review,"BASE",tmp_path)
    monkeypatch.setattr(prior,"BASE",tmp_path)
    monkeypatch.setattr(prior,"gate",lambda:None)
    strict=prior.bank
    monkeypatch.setattr(prior,"bank",lambda refs,c,m,atlas:strict(refs,c,m,atlas,32,8))
    supplied,programs={},{}
    weights={}
    for scale in ("primary","sensitivity"):
        path=tmp_path/(review.PREFIX+"model")/"weights"/scale
        path.mkdir(parents=True)
        members={}
        for key in ("full","no_atlas","no_sequence","assay","permuted","unscaled"):
            body=key.encode()
            (path/(key+".pt")).write_bytes(body)
            members[key+".pt"]=sha256(body).hexdigest()
        weights[scale]=dump(path/"weights.json",members)
    for task,sites in prior.SITES.items():
        root=tmp_path/("2026-12-18-systems-redistribution-external-"+task)
        raw_files={}
        panels={}
        for site,r in sites.items():
            refs,parts,raw,chrom=fake(r)
            panels[site]=[refs,*parts]
            raw_files[site+".npz"]=dump(root/"issued"/(site+".npz"),raw)
        lock=root/"frozen.sha256"
        lock.write_text("test freeze")
        pin=sha256(lock.read_bytes()).hexdigest()
        number=prior.SOURCES[task][0]
        record=dict(synthetic=False,files=raw_files,lock=pin,study=number,locks=prior.EXTERNAL)
        acq=dump(root/"issued/issued.json",record)
        monkeypatch.setitem(prior.SOURCES,task,(number,acq,pin))
        pins=supplied[task]={"acquisition":acq}
        for j,(kind,number) in enumerate(zip(review.LOCKS,(816,817,818,821,822),strict=True)):
            prefix=prior.PREFIX if j<3 else review.PREFIX
            folder=tmp_path/(prefix+kind.removeprefix("transfer_"))/task/("issued" if j==0 else "predictions")
            programs[kind]={"code":"pin"}
            info=dict(code=programs[kind],study=number,experiment=task,synthetic=False,lock=review.LOCKS[kind])
            files={}
            if j:
                info.update(methods=panels[site][j]["labels"],inputs=pins["inputs"])
                if number==822:
                    info["weights"]=weights
                for key,(location,q) in prior.panels(task).items():
                    name=key+"/forecasts.npz"
                    files[name]=dump(folder/name,panels[location][j])
            else:
                info.update(acquisition=acq,sites=sites)
                for location,r in sites.items():
                    for i in range(r):
                        name=f"{location}_{i}.npz"
                        files[name]=dump(folder/name,panels[location][0][i])
            pins[kind]=dump(folder/"issued.json",dict(info,files=files))
    return supplied,programs,chrom


@pytest.mark.parametrize("change",["ok","wrong_axis","changed_ensemble","missing","wrong_inputs","weights",
                                    "packet","partial","malformed","wrong_pair"])
def test_supplemental_freeze_precedes_counts(tmp_path,monkeypatch,change):
    records,programs,atlas=simulation(tmp_path,monkeypatch)
    if change=="ok":
        ledger,source=review.prepare("state",records,programs,atlas)
        assert set(ledger)==set(review.LOCKS) and set(source)=={"Brown","Leuven"}
        assert np.array_equal(source["Leuven"],fake(3)[2]["raw"])
        return
    home=tmp_path/(review.PREFIX+"controls")/"drug/predictions"
    path=home/"issued.json"
    note=json.loads(path.read_bytes())
    key="NYU_sensitivity/forecasts.npz"
    if change=="missing":
        del note["files"][key]
    if change=="wrong_inputs":
        note["inputs"]="a"*64
    if change=="wrong_axis" or change=="changed_ensemble":
        entry=fake(2)[1][2]
        if change=="wrong_axis":
            entry["common"]=entry["common"][::-1]
        else:
            entry["predictions"][10]+=.002
        note["files"][key]=dump(home/key,entry)
    records["drug"]["transfer_controls"]=dump(path,note)
    if change=="weights":
        (tmp_path/(review.PREFIX+"model")/"weights/sensitivity/full.pt").write_bytes(b"bad")
    if change=="packet":
        (home/key).write_bytes(b"changed")
    if change=="partial":
        del records["state"]["transfer_model"]
    if change=="malformed":
        records["state"]["transfer_model"]="z"*64
    if change=="wrong_pair":
        records["state"]["transfer_model"]=records["drug"]["transfer_model"]
    monkeypatch.setattr(review.old,"acquisition",lambda *a:pytest.fail("Observed counts accessed early"))
    with pytest.raises(AssertionError):
        review.prepare("state",records,programs,atlas)


def test_control_recovery_blocks_reordered_counts(tmp_path,monkeypatch):
    records,programs,atlas=simulation(tmp_path,monkeypatch)
    folder=tmp_path/"2026-12-18-systems-redistribution-external-state/issued"
    entry=json.loads((folder/"issued.json").read_bytes())
    raw=fake(3)[2]
    raw["raw"][:,0,:,0]+=10.
    entry["files"]["Brown.npz"]=dump(folder/"Brown.npz",raw)
    updated=dump(folder/"issued.json",entry)
    # The control recovery itself catches a deliberately re-signed mismatch.
    monkeypatch.setattr(review.old,"acquisition",lambda *a:(folder,entry["files"]))
    assert updated!=records["state"]["acquisition"]
    with pytest.raises(AssertionError):
        review.prepare("state",records,programs,atlas)


@pytest.mark.parametrize("damage",["none","rank","chromosome","metric","interval","decision","alias","drop"])
def test_verify_every_endpoint_and_saved_rank(tmp_path,damage):
    refs,parts,acquired,chrom=fake(2)
    v=review.old
    raw=acquired["raw"]
    y,ref=v.targets(raw,refs[0]["groups"],1.)
    packet=review.extend(v.bank(refs,*parts[:2],chrom,32,8),*parts[2:])
    names,terms=v.field(["688.zero",*review.NOMINEES,"other"])
    packet["predictions"]=p=packet["predictions"][[v.METHODS.index("688.zero"),149,157,171,154]]
    groups={key:{"unrestricted":np.delete(np.arange(len(names)),names.index(key)),
                 "field":np.array([j for j,t in enumerate(terms) if names.index(key) not in t[:2]])}
            for key in review.NOMINEES}
    stats=v.totals(p,y,ref,chrom,terms)
    n=stats["counts"]
    report=dict(q=1.,genes=len(y),chromosomes=sorted(set(chrom)),
                serial=review.serial_bounds(stats["sums"],n,names,groups))
    for label,idx in v.endpoints(2).items():
        sums=stats["rotation_sums"][list(idx)].mean(0)
        ref_sum=stats["reference"][list(idx)].mean(0)
        report[label],stats[label+"_rank"]=review.endpoint(y[:,idx],p[:,:,idx],ref[:,idx],sums,n,ref_sum,
                                                      names,terms,groups,(32,64))
    if damage=="rank":
        stats["drop2_rank"][0]+=1
    if damage=="chromosome":
        stats["rotation_sums"][0,0,1]+=.01
    if damage=="metric":
        report["omit2"]["metrics"]["reference"]["spearman"]=2.
    if damage=="interval":
        report["all"]["runs"]["32"]["transfer_reliability"]["field"]["upper_pct_99_583333"]=10**4
    if damage=="decision":
        check=report["all"]["decisions"]["99_583333"]["transfer_reliability"]
        check["field"]=not check["field"]
    if damage=="alias":
        report["drop1"]=report["omit1"]
    if damage=="drop":
        del report["drop1"]
    path=tmp_path/"saved.npz"
    report["totals"]=dump(path,stats)
    if damage=="none":
        decisions,summary=review.panel(packet,raw,1.,report,path,names,terms,groups,(32,64))
        assert set(decisions)==set(v.endpoints(2)) and summary["ranks_checked"]==5*len(names)
        assert summary["max_difference"]<1.e-9 and summary["checked_rows"]>0
    else:
        with pytest.raises(AssertionError):
            review.panel(packet,raw,1.,report,path,names,terms,groups,(32,64))


def test_both_paired_decisions_are_necessary(tmp_path,monkeypatch):
    v=review
    monkeypatch.setattr(v,"HERE",tmp_path)
    pins=[]
    for pair in v.old.SITES:
        report=dict(study=824,experiment=pair,review="lock",registry={"same":True},
                    decisions={scale:{m:scale=="primary" or pair=="drug" or m!=v.NOMINEES[2] for m in v.NOMINEES}
                               for scale in ("primary","sensitivity")})
        pins.append(dump(tmp_path/(pair+".json"),report))
    combined=v.combine("lock",*pins)
    assert all(combined["simultaneous"]["primary"].values())
    assert combined["simultaneous"]["sensitivity"]==dict(transport_median=True,transport_shrunk=True,transfer_reliability=False)
    with pytest.raises(AssertionError):
        v.combine("lock",*reversed(pins))
