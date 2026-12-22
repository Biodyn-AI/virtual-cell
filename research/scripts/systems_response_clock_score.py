"""Study 725. Frozen evaluation of protein turnover timing and gene identity."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_protein_kernel_score as old
from scripts import systems_protein_transfer_inputs as views
from scripts.systems_protein_transfer_inputs import digest, require


PLAN = "eb7b0ee447feef4382fd94caa39c984352746eff01f81a76be9cab9fa23489c8"
CLOCK = "84d48d2f3cfef95e39a6c83ff29f1ef1c18d6740817c389a0ee507a9d2783d6e"
BASE = "1ea3a0300cd0da2b182695878a634b4e45428cd7649b58977d39bb638a03cebe"
SCORED = "c3e9c45c3a556e9cd1a41a5984c2a7f604776f4ee30d3252d3186bed82bc2f4e"
FAMILIES = ("original","median","shifted","day","original_shuffle","shifted_shuffle","marginal")
LABELS = ("marginal","native_only","means_only","reassigned","no_crowding","common","recalibrated",
          *(f"{name}_{t}" for t in (24,12) for name in FAMILIES))
ALIASES = {"original_24":"transit","day_24":"constant_protein","original_12":"recent"}
TESTS = ("matched","field")
SITES = old.SITES


def fixed_comparisons(labels):
    """Gain is second MAE minus first MAE. Positive favors the first estimate."""
    pairs = [("marginal",k) for k in LABELS[1:]]
    for t in (24,12):
        for a,b in (("original","median"), ("shifted","day"), ("original","shifted"),
                    ("median","day"), ("original","original_shuffle"), ("shifted","shifted_shuffle"),
                    ("original_shuffle","shifted_shuffle")):
            pairs.append((f"{a}_{t}", f"{b}_{t}"))
    pairs.extend((f"{k}_12",f"{k}_24") for k in FAMILIES)
    return [[labels.index("724."+k) for k in pair] for pair in pairs]


def field(labels):
    require(len(labels)==281 and labels[260:]==["724."+name for name in LABELS], "Unexpected nominees")
    names,spec = old.build_field(labels)
    i,j = np.array([s[:2] for s in spec]).T
    own = (i==260)|(j==260)
    single = i==j
    # The 714/715 families may consume protein labels from other programs.
    limited = ((i<221)|(i>=260)) & ((j<221)|(j>=260))
    rival = ~own
    masks = dict(field=rival,singles=single&rival,pairs=~single&rival,own_pairs=own&~single,
                 matched=limited&rival,matched_singles=limited&rival&single,
                 matched_pairs=limited&rival&~single,matched_own=limited&own&~single,
                 legacy=j<260,old=j<209,unsupervised=j<221,added=(i>=221)&(j<260),
                 clock=i>260,clock_singles=(i>260)&single,
                 clock_old=(i<221)&(j>260),clock_added=(i>=221)&(i<260)&(j>260))
    groups = {k:np.flatnonzero(mask).tolist() for k,mask in masks.items()}
    require((len(names),len(groups["matched"]),len(groups["field"]))==(118301,87001,117460),
            "Incomplete comparison field")
    return dict(names=names,spec=spec,labels=labels,groups=groups,nominee=260,
                bounds=old.BOUNDS,effects=fixed_comparisons(labels))


def check(base, packet):
    z = packet["protein"]
    require(packet["valid"].dtype==bool and np.array_equal(packet["valid"],base["valid"])
            and np.array_equal(packet["genes"],base["genes"]) and np.array_equal(packet["names"],LABELS)
            and np.array_equal(packet["minutes"],1440) and z.dtype==np.float64 and np.isfinite(z).all()
            and z.shape==(21,len(base["genes"])) and not z[:,~base["valid"]].any(),
            "Invalid axes or predictions")
    gaps = {}
    source = base["names"].tolist()
    for new,prior in ALIASES.items():
        ref = base["predictions"][source.index("713."+prior)]
        gaps[new] = float(np.max(np.abs(z[LABELS.index(new)]-ref)))
    require(max(gaps.values())<=1.e-8,"713 controls not reproduced")
    return gaps


def fixed_panel(y,p,chrom,take):
    """No recomputation of the full-roster median on the covered subset."""
    require(take.dtype==bool and take.shape==y.shape, "Invalid clock subset")
    return old.points(y[take],p[:,take],chrom[take],[(k,k,1.) for k in range(len(p))])


def contrasts(panel, pairs, draws):
    w = old.weights(len(panel["counts"]),draws)
    indices = sorted({k for pair in pairs for k in pair})
    errors = (w @ panel["sums"][:,indices]) / (w @ panel["counts"])[:,None]
    rows = []
    for i,j in pairs:
        x = errors[:,indices.index(i)]
        rival = errors[:,[indices.index(j)]]
        limits,bad = old.naive(x,rival)
        row = old._row(panel,i,[j],"effect",draws,limits[0],bad[0])
        rows.append(dict(candidate=i,**row))
    return rows


def positive(rows):
    return bool(rows and all(r["gain"]>0 and r["lower_97_5"]>0 and min(r["omissions"])>0 for r in rows))


ISSUE = "364d8f062c690e164b77bc7a2e32b3d0375d712a8eb16b06c0276e6d9543a3d1"


def clock_checks(clock):
    take = clock["covered"]
    raw = clock["original"]
    order = clock["order"]
    require(take.dtype==bool and take.any() and np.array_equal(np.sort(order),np.arange(len(raw)))
            and np.array_equal(take,take[order]) and np.isfinite(raw).all() and (raw>0.).all()
            and (raw[~take]==1440.).all() and (clock["day"]==1440.).all(), "Invalid clock coverage")
    center = float(np.median(raw[take]))
    require(np.array_equal(clock["median"], np.where(take,center,1440.))
            and np.allclose(clock["shifted"],np.where(take,raw*(1440./center),1440.),rtol=0.,atol=1.e-10)
            and all(np.array_equal(clock[name+"_shuffle"],clock[name][order])
                    for name in ("original","shifted")), "Invalid scaling or shuffling")
    return center


def check_effects(table, rows, nominee):
    """Check that all marginal-versus-control limits match the independent fixed table."""
    for row in rows:
        if row["candidate"]==nominee:
            j = int(np.searchsorted(table["indices"],row["winner"]))
            require(table["indices"][j]==row["winner"] and np.allclose(
                table["intervals"][j], [row[k] for k in old.BOUNDS], atol=2.e-10,rtol=0.),
                "Inconsistent fixed intervals")


def sources(root):
    return (root.parent/"2026-12-18-systems-protein-kernel-test",
            root.parent/"2026-12-18-systems-response-clock"/"issued",
            root.parent/"2026-12-18-systems-protein-transfer-inputs")


def signature(root):
    views._verify(root/"plan.md",PLAN)
    views._verify(Path("docs/repeat_systems_response_clock_test_plan.md"),PLAN)
    views._verify(Path("docs/repeat_systems_response_clock_plan.md"),CLOCK)
    return {f.name:digest(f) for f in (Path(__file__),Path(old.__file__),Path(views.__file__),
            Path("tests/test_systems_response_clock_score.py"),Path("src/vhcell/systems_field.py"),
            root/"env.sh",root/"bounds.cpp",root/"bounds.dylib")}


def prepare(root,pin):
    require(pin==ISSUE,"Wrong forecast pin")
    base,clock,_ = sources(root)
    permitted = {base/"prepared.json",clock/"issued.json",clock/"clocks.npz"}
    permitted.update(path/(site+".npz") for site in SITES for path in (base/"frozen",clock))
    sys.addaudithook(old.guard(root.parent,permitted,root))
    previous = views._json(base/"prepared.json",BASE)
    forecast = views._json(clock/"issued.json",pin)
    code = signature(root)
    require(forecast["plan"]==CLOCK and forecast["study"]==724 and forecast["nominee"]=="marginal"
            and forecast["prior"]==old.P713 and tuple(forecast["names"])==LABELS
            and set(forecast["programs"])==set(SITES) and previous["issues"]["713"]==forecast["prior"]
            and all(code[k]==v for k,v in previous["signatures"].items() if k in code), "Prior mismatch")
    for filename,sha in forecast["code"].items():
        views._verify(Path(filename),sha)
    clocks = views._read(clock/"clocks.npz",forecast["files"]["clocks.npz"])
    median = clock_checks(clocks)
    require(median==forecast["observed_median"] and clocks["covered"].sum()==6758,"Wrong clock study")
    frozen = root/"frozen"
    frozen.mkdir()
    programs = {}
    labels = None
    for site in SITES:
        key = site+".npz"
        basis = views._read(base/"frozen"/key,previous["files"][site]["sha256"])
        candidate = views._read(clock/key,forecast["files"][key])
        require(np.array_equal(basis["genes"],clocks["genes"]) and basis["genes"].shape==(19301,)
                and np.array_equal(basis["minutes"],[1440]), "Changed axes")
        gaps = check(basis,candidate)
        report = forecast["programs"][site]
        require(report["precision"]<.001 and report["gaps"]["supply"]<=1.e-8 and
                all(value==report["gaps"][name] for name,value in gaps.items()), "Wrong numerical release")
        names = basis["names"].tolist()+["724."+name for name in LABELS]
        require(labels is None or names==labels, "Mismatched sites")
        labels = names
        packet = {k:basis[k] for k in ("genes","minutes","chromosome","valid")}
        packet.update(names=np.array(names),covered=clocks["covered"],
                      predictions=np.vstack([basis["predictions"],candidate["protein"]]))
        programs[site] = dict(gaps=gaps,precision=report["precision"],sha256=views._save(frozen/key,packet))
        print(site,programs[site],flush=True)
    require(signature(root)==code,"Source drift")
    doc = field(labels)
    with (root/"field.json").open("x") as f:
        json.dump(doc,f,separators=(",",":"))
    views._write(root/"prepared.json",dict(study=725,plan=PLAN,issued=ISSUE,base=BASE,
                historical=SCORED,signatures=code,field=digest(root/"field.json"),programs=programs,
                groups={k:len(v) for k,v in doc["groups"].items()},median=median,coverage=6758,
                inputs={str(p.relative_to(root.parent)):digest(p) for p in sorted(permitted)}))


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
    subset = fixed_panel(y,predictions,chromosome,p["covered"][mask])
    ids = doc["groups"]["legacy"]
    with np.load(views._verify((base/stem).with_name("loss.npz"),earlier["files"]["loss.npz"])) as f:
        require(all(np.array_equal(totals[k],f[k]) for k in ("counts","chromosomes")),
                "Different chromosome coverage")
        errors = {k:float(np.max(abs(totals[k][...,ids]-f[k]))) for k in ("points","omissions","sums")}
    require(max(errors.values())<1.e-12,"Differences from 716")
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
    gains = {key:float(y[groups[key]].min()-y[idx]) for key in TESTS}
    schedule = old.schedule(panel,gains.values())
    counts = dict(n=int(totals["counts"].sum()),covered=int(subset["counts"].sum()))
    print(site,panel,counts,"gains",gains,"schedule",schedule,"716 replay",replay,flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    files = {"loss.npz":old.save_arrays(folder/"loss.npz",totals|diagnostic),
             "covered.npz":old.save_arrays(folder/"covered.npz",subset)}
    compute = old.accelerator(root/"bounds.dylib")
    performed = {}
    for draws in schedule:
        table = old.uncertainty(totals,{"marginal":idx},{"marginal":groups},draws,
                                chunk=80 if draws==16384 else 32,compute=compute)["marginal"]
        selected = table.pop("selected")
        singles = old.individuals(totals,table,idx,draws,len(doc["labels"]))
        require(len(singles)==280 and len(table["indices"])==118300, "Missing fixed rival")
        effects = {k:contrasts(x,doc["effects"],draws) for k,x in (("all",totals),("covered",subset))}
        check_effects(table,effects["all"],idx)
        for key in TESTS:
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
        for key in TESTS:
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
                    passed=positive(main),strict=positive(main) and all(x>0 for x in omitted.values()),
                    omissions=omitted,reversals=flips))
    tests = {key:{level:{gate:all(decisions[site][key][gate] for site in SITES[:count])
             for gate in ("passed","strict")} for level,count in (("two",2),("three",3))}
             for key in TESTS}
    print(tests)
    views._write(root/"assessment.json",dict(study=725,prepared=pin,reports=stamps,tests=tests,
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
