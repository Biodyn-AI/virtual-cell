"""Study 735. Paired historical assessment of the locked RNA-history learner."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np

from scripts import systems_protein_history_issue as fresh
from scripts import systems_protein_kernel_score as old
from scripts import systems_response_clock_score as clock
from scripts import systems_protein_transfer_inputs as views
from scripts.systems_protein_transfer_inputs import digest, require

PLAN = "58a9439385584c0277c540fa7a5a7d052ae53485ceac6a2b00f79e1d0d32611e"
LOCK = "7031a6517c2b4ddf7fffd4bd3d12859ffa119ac82bec1214b493814e0fd60161"
ISSUE = "4d3ccea7b9282a8c9dc576eb9d7a62d6d5d7050968d1df53a6d6050ef6a69dbb"
BASE = "a122b3a15f1b7e867feb52829e6d5bd9d111d1b1129cda30c497bc79ed242c1e"
SCORED = "affd3ea79594f4e8a3244077104a751f24e1c7679675c4dffd5491035a0a3537"
SITES = views.SITES


def field(labels):
    require(len(labels)==312 and labels[281:]==["734."+k for k in fresh.LABELS]
            and labels[260:281]==["724."+k for k in clock.LABELS],"Unexpected label order")
    names,spec = old.build_field(labels)
    i,j = np.array([s[:2] for s in spec]).T
    own = (i==281)|(j==281)
    pair,legacy,new = i!=j,j<281,i>281
    # Residual matching in matched_raw still uses protein labels.
    raw = np.isin(labels,["734."+k for k in fresh.RAW])
    free = np.array([(k<221 or 260<=k<281 or raw[k]) for k in range(len(labels))])
    masks = dict(field=~own,singles=~own&~pair,pairs=~own&pair,own_pairs=own&pair,
                 legacy=legacy,legacy_singles=legacy&~pair,old=j<209,
                 supervised=~free[i]&~free[j]&~own,unsupervised=free[i]&free[j],
                 added=new,added_singles=new&~pair,cross=(i<281)&(j>281),
                 controls=i>=302,control_singles=(i>=302)&~pair,raw=raw[i]&raw[j],added_pairs=new&pair)
    groups = {k:np.flatnonzero(m).tolist() for k,m in masks.items()}
    effects = [(281,k) for k in range(282,312)]
    idx = labels.index("734.kinetic")
    effects += [(idx,labels.index("734."+k)) for k in fresh.RAW[1:]]
    effects.extend([(labels.index("734.matched_raw"),idx),(idx,260)])
    require(len(names)==145860 and len(groups["field"])==144926 and len(effects)==41,
            "Incomplete comparison field")
    return dict(names=names,spec=spec,labels=labels,groups=groups,nominee=281,
                bounds=old.BOUNDS,effects=effects)


def check(base,packet):
    axes = ("genes","chromosome","valid","minutes")
    require(set(packet)==set(axes)|{"predictions","names"} and
            all(np.array_equal(base[k],packet[k]) for k in axes) and
            np.array_equal(packet["names"],fresh.LABELS),"Prediction axes")
    z = packet["predictions"]
    require(z.dtype==np.float64 and z.shape==(31,len(base["genes"])) and np.isfinite(z).all()
            and not z[:,~base["valid"]].any(),"Invalid history estimates")


def sources(root):
    return (root.parent/"2026-12-18-systems-response-clock-test",
            root.parent/"2026-12-18-systems-protein-history",
            root.parent/"2026-12-18-systems-protein-transfer-inputs")


def signature(root):
    views._verify(root/"plan.md",PLAN)
    views._verify(Path("docs/repeat_systems_protein_history_test_plan.md"),PLAN)
    return {f.name:digest(f) for f in (Path(__file__),Path(clock.__file__),Path(old.__file__),
            Path(views.__file__),Path("tests/test_systems_protein_history_score.py"),
            Path("src/vhcell/systems_field.py"),root/"env.sh",root/"bounds.cpp",root/"bounds.dylib")}


def prepare(root,pin):
    require(pin==ISSUE,"Wrong forecast pin")
    base,bank,_ = sources(root)
    folder = bank/"issued"
    allowed = {base/"prepared.json",folder/"issued.json",bank/"plan.md",bank/"freeze.json"}
    for site in SITES:
        allowed.update({folder/(site+".npz"),folder/(site+".json"),base/"frozen"/(site+".npz"),
                        bank/("verify_"+site+".json")})
    sys.addaudithook(old.guard(root.parent,allowed,root))
    previous = views._json(base/"prepared.json",BASE)
    forecast = views._json(folder/"issued.json",pin)
    code = signature(root)
    require(fresh.identity(bank)==views._json(bank/"freeze.json",LOCK)
            and forecast["lock"]==LOCK and forecast["study"]==734 and forecast["nominee"]=="history"
            and forecast["public"]==old.P712 and forecast["archives"]==fresh.ARCHIVES
            and forecast["plan"]==fresh.PLAN and previous["issued"]==clock.ISSUE
            and all(code[k]==v for k,v in previous["signatures"].items() if k in code),"Prior mismatch")
    for filename,sha in forecast["code"].items():
        views._verify(Path(filename),sha)
    frozen = root/"frozen"
    frozen.mkdir()
    programs = {}
    labels = None
    for site in SITES:
        worker = views._json(folder/(site+".json"),forecast["workers"][site])
        replay = json.loads((bank/("verify_"+site+".json")).read_bytes())
        key = site+".npz"
        require(worker["held"]==site==replay["held"] and set(worker["training"])==set(SITES)-{site}
                and worker["sha256"]==forecast["files"][key] and worker["lock"]==LOCK
                and {root.parent/k for k in worker["opened"]}==fresh.permitted(bank,site)[1]
                and replay["issue"]==pin and max(replay["delta"])<1.e-8,"Worker audit failed")
        basis = views._read(base/"frozen"/key,previous["programs"][site]["sha256"])
        candidate = views._read(folder/key,forecast["files"][key])
        check(basis,candidate)
        names = basis["names"].tolist()+["734."+k for k in fresh.LABELS]
        require(labels is None or names==labels,"Mismatched sites")
        labels = names
        packet = {**basis,"names":np.array(names),
                  "predictions":np.vstack([basis["predictions"],candidate["predictions"]])}
        programs[site] = dict(sha256=views._save(frozen/key,packet))
    require(signature(root)==code,"Source drift")
    doc = field(labels)
    with (root/"field.json").open("x") as f:
        json.dump(doc,f,separators=(",",":"))
    views._write(root/"prepared.json",dict(study=735,plan=PLAN,issued=ISSUE,base=BASE,
                historical=SCORED,signatures=code,field=digest(root/"field.json"),programs=programs,
                groups={k:len(v) for k,v in doc["groups"].items()},
                inputs={str(p.relative_to(root.parent)):digest(p) for p in sorted(allowed)}))


def read_lock(root,pin):
    lock = views._json(root/"prepared.json",pin)
    require(lock["plan"]==PLAN and lock["issued"]==ISSUE and lock["historical"]==SCORED
            and lock["base"]==BASE and lock["signatures"]==signature(root),"Altered assessment")
    return lock


def inputs(root,pin,site,panel):
    base,_,reference = sources(root)
    stem = f"assessed/{site}/{panel}/report.json"
    permitted = {reference/"issued.json",reference/"score_only"/(site+".npz"),
                 base/"assessment.json",base/stem,(base/stem).with_name("loss.npz")}
    sys.addaudithook(old.guard(root.parent,permitted,root))
    lock = read_lock(root,pin)
    doc = views._json(root/"field.json",lock["field"])
    p = views._read(root/"frozen"/(site+".npz"),lock["programs"][site]["sha256"])
    require(p["names"].tolist()==doc["labels"],"Label changes")
    prior = views._json(base/"assessment.json",SCORED)
    earlier = views._json(base/stem,prior["reports"][stem])
    require(prior["prepared"]==earlier["prepared"]==BASE and earlier["site"]==site
            and earlier["panel"]==panel,"Wrong historical panel")
    answer = views.load_answers(reference,site,old.P712)
    y = old.panel_values(p,answer,panel,earlier["mask"])
    mask = answer["mask"]
    predictions = p["predictions"][:,mask]
    chromosome = p["chromosome"][mask]
    totals = old.points(y,predictions,chromosome,doc["spec"])
    subset = clock.fixed_panel(y,predictions,chromosome,p["covered"][mask])
    ids = doc["groups"]["legacy"]
    with np.load(views._verify((base/stem).with_name("loss.npz"),earlier["files"]["loss.npz"])) as f:
        require(all(np.array_equal(totals[k],f[k]) for k in ("counts","chromosomes")),
                "Different chromosome coverage")
        errors = {k:float(np.max(abs(totals[k][...,ids]-f[k]))) for k in ("points","omissions","sums")}
    require(max(errors.values())<1.e-12,"Differences from 725")
    diagnostic = old.diagnostics(y,predictions)
    return doc,totals,subset,diagnostic,earlier["mask"],errors


def assess(root,pin,site,panel):
    require(site in SITES and (panel=="primary" or
            (site!="EMBL" and panel in ("omit1","omit2","omit3"))),"Wrong program or omission")
    folder = root/"assessed"/site/panel
    target = folder/"report.json"
    if target.exists():
        record = json.loads(target.read_bytes())
        require(record["prepared"]==pin and record["site"]==site and record["panel"]==panel,
                "Unexpected prior panel")
        for name,value in record["files"].items():
            views._verify(folder/name,value)
        return
    doc,totals,subset,diagnostic,mask,replay = inputs(root,pin,site,panel)
    idx,groups = doc["nominee"],doc["groups"]
    y = totals["points"]
    gains = {key:float(y[groups[key]].min()-y[idx]) for key in ("field",)}
    schedule = old.schedule(panel,gains.values())
    counts = dict(n=int(totals["counts"].sum()),covered=int(subset["counts"].sum()))
    print(site,panel,counts,"gains",gains,"schedule",schedule,"725 replay",replay,flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    files = {"loss.npz":old.save_arrays(folder/"loss.npz",totals|diagnostic),
             "covered.npz":old.save_arrays(folder/"covered.npz",subset)}
    compute = old.accelerator(root/"bounds.dylib")
    performed = {}
    for draws in schedule:
        table = old.uncertainty(totals,{"history":idx},{"history":groups},draws,
                                chunk=80 if draws==16384 else 32,compute=compute)["history"]
        selected = table.pop("selected")
        singles = old.individuals(totals,table,idx,draws,len(doc["labels"]))
        require(len(singles)==311 and len(table["indices"])==145859, "Missing fixed rival")
        effects = {k:clock.contrasts(x,doc["effects"],draws) for k,x in (("all",totals),("covered",subset))}
        clock.check_effects(table,effects["all"],idx)
        for key in ("field",):
            row = next(r for r in selected if r["group"]==key)
            require(row["gain"]==gains[key],"Winner mismatch")
            print(draws,key,doc["names"][row["winner"]],row["gain_pct"],row["lower_pct_97_5"],
                  row["upper_pct_97_5"],min(row["omissions"]),max(row["omissions"]),flush=True)
        name = f"fixed_{draws}.npz"
        files[name] = old.save_arrays(folder/name,table)
        performed[draws] = dict(groups=selected,singles=singles,effects=effects)
        del table
    read_lock(root,pin)
    views._write(target,dict(site=site,panel=panel,prepared=pin,mask=mask,seed=655,draws=schedule,
                 replay=replay,files=files,comparisons=performed,**counts))


def summary(root,pin):
    lock = read_lock(root,pin)
    doc = views._json(root/"field.json",lock["field"])
    stamps,decisions,components = {},{},{}
    for site in SITES:
        panels = {}
        for panel in (["primary"] if site=="EMBL" else ["primary","omit1","omit2","omit3"]):
            folder = root/"assessed"/site/panel
            path = folder/"report.json"
            record = json.loads(path.read_bytes())
            require(record["prepared"]==pin and record["site"]==site and record["panel"]==panel,
                    "Panel mismatch")
            for name,value in record["files"].items():
                views._verify(folder/name,value)
            stamps[str(path.relative_to(root))] = digest(path)
            panels[panel] = list(record["comparisons"].values())
        decisions[site],components[site] = {},{}
        for key in ("field",):
            by_panel = {panel:[next(r for r in trial["groups"] if r["group"]==key) for trial in runs]
                        for panel,runs in panels.items()}
            main = by_panel.pop("primary")
            removed = {k:v[0]["gain"] for k,v in by_panel.items()}
            winner = doc["names"][main[0]["winner"]]
            decisions[site][key] = dict(passed=old.passed(main),winner=winner,
                strict=old.passed(main) and all(x>0 for x in removed.values()),omissions=removed,primary=main)
        for subset in ("all","covered"):
            components[site][subset] = []
            for j,(i,k) in enumerate(doc["effects"]):
                bank = {p:[trial["effects"][subset][j] for trial in runs] for p,runs in panels.items()}
                require(all(r["candidate"]==i and r["winner"]==k for runs in bank.values() for r in runs),
                        "Component contrast mismatch")
                main = bank.pop("primary")
                omitted = {p:rows[0]["gain"] for p,rows in bank.items()}
                flips = [p for p,g in omitted.items() if np.sign(g)!=np.sign(main[0]["gain"])]
                components[site][subset].append(dict(candidate=doc["names"][i],reference=doc["names"][k],
                    passed=clock.positive(main),strict=clock.positive(main) and all(x>0 for x in omitted.values()),
                    omissions=omitted,reversals=flips))
    tests = {key:{level:{gate:all(decisions[site][key][gate] for site in SITES[:count])
             for gate in ("passed","strict")} for level,count in (("two",2),("three",3))}
             for key in ("field",)}
    print(tests)
    views._write(root/"assessment.json",dict(study=735,prepared=pin,reports=stamps,tests=tests,
                                            decisions=decisions,components=components))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare","assess","summary"))
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("site", choices=SITES, nargs="?")
    parser.add_argument("panel", choices=("primary","omit1","omit2","omit3"), nargs="?")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.step=="prepare":
        prepare(root,args.pin)
    elif args.step=="assess":
        assess(root,args.pin,args.site,args.panel)
    else:
        summary(root,args.pin)


if __name__=="__main__":
    main()
