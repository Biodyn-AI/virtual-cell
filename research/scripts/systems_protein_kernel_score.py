"""Study 716. Preflight and assessment of locked historical protein-transfer forecasts."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts import systems_protein_transfer_inputs as views
from scripts.systems_protein_transfer_inputs import digest, require
from vhcell.systems_field import build_field


PLAN = "10224fabf5cc56fb0d9df5d63bc5ec14539e076af74ebcf2a6477de0ddf8553e"
P712 = "c444526c3b183a4cb3f79b3237479adca0aeadb3aba910076cce03bb0189c9fd"
P713 = "95ce83ff398835300824fa655fa3c0e0ae7c4e83c7d1bd29b6ddcea654aa9c4c"
P715 = "2eefb2078f78fdc23ca7081516fac18894f628e3e66d67eaf03d9852594a6f81"
API = "4daa1b62fcf06a411fe81acb21e9564581f9c4e312c8dbd80fb6e9ee4c6582c8"
FOCAL = {"primary": "714.hierarchical", "secondary": "713.transit"}
TRANSIT = ("transit", "no_competition", "no_transit", "no_crowding", "no_age", "age_shuffle",
           "unscaled", "constant_protein", "half_speed", "double_speed", "recent", "linear")
KERNEL = ("hierarchical", "prior", "reliability_mean", "transit_mean", "no_transit",
          "no_graph", "no_matching", "no_local", "no_sequence", "constant_context",
          "gaussian", "weak", "strong", "shuffle_graph", "shuffle_matching", "ridge_all", "tree_all")
BOUNDS = ("lower_97_5", "lower_95", "upper_95", "upper_97_5",
          "lower_pct_97_5", "lower_pct_95", "upper_pct_95", "upper_pct_97_5")
SITES = views.SITES


def field(labels):
    require(len(labels) == 260 and labels[209:221] == ["713."+k for k in TRANSIT]
            and labels[221:238] == ["714."+k for k in KERNEL]
            and all(k.startswith("715.") for k in labels[238:]), "Unexpected individual order")
    names, spec = build_field(labels)
    i, j = np.array([s[:2] for s in spec]).T
    groups = {}
    for key, end in [("primary", 260), ("secondary", 221)]:
        m = labels.index(FOCAL[key])
        inside = j < end
        owns = (i == m) | (j == m)
        rival = inside & ~owns
        old = j < 209
        single = i == j
        parts = dict(field=rival, singles=rival & single, pairs=rival & ~single,
                     own_pairs=inside & owns & ~single, old=old,
                     old_singles=old & single, old_pairs=old & ~single)
        if key == "primary":
            transfer = rival & (i >= 221)
            parts.update(unsupervised=j < 221, transfer=transfer,
                         supervised=transfer & (i != 222) & (j != 222),
                         controls=i >= 238, control_singles=(i >= 238) & single,
                         kernel=transfer & (j < 238), kernel_singles=transfer & (j < 238) & single,
                         cross=rival & (i < 221) & (j >= 221))
        else:
            parts.update(variants=rival & (i >= 209), cross=rival & (i < 209) & (j >= 209))
        groups[key] = {k: np.flatnonzero(part).tolist() for k, part in parts.items()}
    require(len(names) == 101270 and len(groups["primary"]["field"]) == 100492
            and len(groups["secondary"]["field"]) == 72490, "Incomplete field")
    return names, spec, groups


def points(y, predictions, chromosomes, spec, chunk=48):
    require(y.ndim == 1 and y.shape == chromosomes.shape and predictions.shape[1:] == y.shape
            and np.isfinite(y).all() and np.isfinite(predictions).all(), "Incomplete panel")
    order = np.argsort(chromosomes, kind="stable")
    chrom, first, counts = np.unique(chromosomes[order], return_index=True, return_counts=True)
    require(len(counts) > 1, "Too few chromosome groups")
    p, truth = np.ascontiguousarray(predictions[:, order]), y[order]
    sums = np.empty((len(counts), len(spec)))
    left, right, w = np.asarray(spec).T
    left, right = left.astype(int), right.astype(int)
    for start in range(0, len(spec), chunk):
        idx = slice(start, start+chunk)
        block = w[idx,None]*p[left[idx]] + (1.-w[idx,None])*p[right[idx]]
        block -= truth
        np.abs(block, out=block)
        sums[:,idx] = np.add.reduceat(block, first, axis=1).T
    total = sums.sum(axis=0)
    return dict(chromosomes=chrom, counts=counts, sums=sums, points=total/len(y),
                omissions=(total-sums)/(len(y)-counts[:,None]))


def diagnostics(y, predictions):
    delta = predictions-y
    good = y != 0
    agreement = np.full(len(predictions), np.nan)
    if good.any():
        agreement = .5+.5*np.mean(np.sign(predictions[:,good])*np.sign(y[good]), axis=1)
    centered = predictions-predictions.mean(axis=1, keepdims=True)
    y0 = y-y.mean()
    scale = np.linalg.norm(centered,axis=1)*np.linalg.norm(y0)
    return dict(bias=delta.mean(axis=1), mse=(delta**2).mean(axis=1), direction=agreement,
                correlation=np.divide(centered@y0, scale, out=np.full_like(scale,np.nan),
                                      where=(scale>0) & (np.ptp(predictions,axis=1)>0) & (np.ptp(y)>0)))


def naive(chosen, alternatives):
    """Literal reference. A zero denominator invalidates only its percentage interval."""
    gain = alternatives-chosen[:,None]
    pct = np.divide(100*gain, alternatives, out=np.full_like(gain,np.nan), where=alternatives>0)
    intervals = np.hstack([np.quantile(x,[.0125,.025,.975,.9875],axis=0).T for x in (gain,pct)])
    return intervals, np.sum(alternatives==0, axis=0)


def weights(width, draws):
    pick = np.random.default_rng(655).integers(width, size=(draws,width))
    w = np.zeros((draws,width))
    np.add.at(w, (np.arange(draws)[:,None],pick), 1.)
    return w


def _row(panel, m, ids, group, draws, bounds, bad):
    idx = np.asarray(ids)
    best = int(idx[panel["points"][idx].argmin()])
    index = idx[panel["omissions"][:, idx].argmin(axis=1)]
    loss, other = panel["points"][[m,best]]
    drop = panel["omissions"]
    differences = drop[np.arange(len(drop)),index] - drop[:,m]
    return dict(group=group, winner=best, rivals=len(idx), loss=float(loss), rival_loss=float(other),
                gain=float(other-loss), gain_pct=float(100*(other-loss)/other) if other else None,
                undefined=int(bad), draws=draws, omissions=differences.tolist(), omission_indices=index.tolist(),
                **{k:float(v) if np.isfinite(v) else None for k,v in zip(BOUNDS,bounds,strict=True)})


def uncertainty(panel, nominees, groups, draws, *, chunk=80, compute=naive):
    """One stream of fixed-column losses. Reselect all group minima on exactly the same draws."""
    w = weights(len(panel["counts"]), draws)
    denom = w@panel["counts"]
    sums = np.ascontiguousarray(panel["sums"].T)
    selected = list(nominees)
    chosen = (sums[list(nominees.values())] @ w.T)/denom
    membership = np.zeros((len(sums),sum(map(len,groups.values()))),bool)
    fixed = np.zeros((len(sums),len(selected)),bool)
    columns = []
    output = {}
    for j,key in enumerate(selected):
        for tag, idx in groups[key].items():
            membership[idx,len(columns)] = True
            columns.append((key,tag))
        fixed[groups[key]["field"]+groups[key].get("own_pairs",[]),j] = True
        idx = np.flatnonzero(fixed[:,j])
        output[key] = dict(indices=idx, intervals=np.empty((len(idx),8)),
                           undefined=np.empty(len(idx),int), selected=[])
    best = np.full((len(columns),draws),np.inf)
    offset = np.zeros(len(selected),int)
    for start in range(0,len(sums),chunk):
        take = slice(start,start+chunk)
        losses = sums[take]@w.T
        losses /= denom
        minima = {}
        for k, mask in enumerate(membership[take].T):
            if mask.any():
                # Many contests have the same eligible columns in this block.
                token = mask.tobytes()
                if token not in minima:
                    local = losses if mask.all() else losses[mask]
                    minima[token] = local.min(axis=0)
                np.minimum(best[k],minima[token],out=best[k])
        for j,key in enumerate(selected):
            active = fixed[take,j]
            if active.any():
                block = losses if active.all() else losses[active]
                limits, bad = compute(chosen[j],block.T)
                slots = slice(offset[j],offset[j]+len(block))
                output[key]["intervals"][slots] = limits
                output[key]["undefined"][slots] = bad
                offset[j] += len(block)
    for j,key in enumerate(selected):
        require(offset[j] == len(output[key]["indices"]), "Missing fixed intervals")
        loc = [k for k,(model,tag) in enumerate(columns) if model==key]
        bounds, bad = naive(chosen[j], best[loc].T)
        for k,(tag,idx) in enumerate(groups[key].items()):
            output[key]["selected"].append(_row(panel,nominees[key],idx,tag,draws,bounds[k],bad[k]))
    return output


def schedule(panel, gains):
    return [16384,65536] if panel == "primary" and max(gains)>0 else [16384]


def passed(records):
    return bool([r["draws"] for r in records] == [16384,65536]
                and all(r["gain"]>0 and r["lower_97_5"]>0 and min(r["omissions"])>0 for r in records))


def guard(base, permitted, output):
    def audit(event, args):
        if event == "socket.connect":
            raise PermissionError("Offline only")
        if event == "open" and isinstance(args[0],(bytes,str)):
            path = Path(os.fsdecode(args[0])).resolve()
            if base in path.parents and path not in permitted and output not in path.parents:
                raise PermissionError("Unauthorized measurement file "+str(path))
    return audit


def accelerator(path):
    """Optional C++ routine implementing the exact naive quantiles with O(draws) scratch."""
    binding = ctypes.CDLL(str(path)).bounds
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    integers = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    binding.argtypes = [ctypes.c_int, ctypes.c_int, doubles, doubles, doubles, integers]
    binding.restype = ctypes.c_int

    def intervals(chosen, alternatives):
        n, m = alternatives.shape
        require(chosen.shape == (n,), "Draw axes differ")
        out = np.empty((m,8))
        missing = np.empty(m,np.int64)
        code = binding(n, m, np.ascontiguousarray(chosen), np.ascontiguousarray(alternatives.T),
                       out, missing)
        require(code == 0, "Invalid native calculation")
        return out, missing
    return intervals



P714 = "c43fc749b2dcf67ca2fffbf16c559cbbfc85dbcca83333f4b1a21c7e0aa81649"
ISSUES = {712:P712,713:P713,714:P714,715:P715}
SUBDIRS = {695:"assembly-test", 712:"protein-transfer-inputs", 713:"ribosome-transit",
           714:"protein-kernel", 715:"protein-transfer-controls"}


def folders(root):
    return {i:root.parent/("2026-12-18-systems-"+key) for i,key in SUBDIRS.items()}


def check_forecast(source, packet, labels, transit=False):
    keys = ("genes","valid") if transit else ("genes","valid","chromosome")
    clock = [0,180,360,720,1080,1440] if transit else [1440]
    p = packet["protein" if transit else "predictions"]
    require(all(np.array_equal(source[k], packet[k]) for k in keys)
            and np.array_equal(packet["minutes"],clock) and np.array_equal(packet["names"],labels)
            and packet["valid"].dtype == bool and p.shape == (len(labels),len(source["genes"]))
            and p.dtype == np.float64 and np.isfinite(p).all()
            and not p[:,~source["valid"]].any(), "Misaligned forecast, clock or mask")
    return p


def check_worker(prior, site, doc, inventory):
    reads = doc[inventory]
    expected = {str(f.relative_to(prior.parent)) for f in views.permitted_paths(prior,site)}
    require(doc["training"] == [s for s in SITES if s!=site]
            and {x for x in reads if x.startswith(prior.name+"/")} == expected
            and not any("score_only" in x or ("folds/" in x and x not in expected) for x in reads),
            "Wrong training or score access")


def signatures(root):
    views._verify(root/"plan.md", PLAN)
    views._verify(Path("docs/repeat_systems_protein_kernel_test_plan.md"), PLAN)
    paths = [Path(__file__),Path(views.__file__),Path("src/vhcell/systems_field.py"),
             Path("tests/test_systems_protein_kernel_score.py"),root/"env.sh",
             root/"build.sh",root/"bounds.cpp",root/"bounds.dylib"]
    return {f.name:digest(f) for f in paths}


def authenticate(paths, site, kernel, control):
    direct = views._json(paths[714]/"workers"/site/"issued.json",kernel["workers"][site])
    other = views._json(paths[715]/"issued"/(site+".json"),control["programs"][site])
    check_worker(paths[712],site,direct,"read")
    check_worker(paths[712],site,other,"opened")
    key = site+".npz"
    require(direct["program"] == other["held"] == site
            and all(direct[k] == kernel[k] for k in ("study","names","code","plan","prior","folds"))
            and direct["files"] == {key:kernel["files"][key]}
            and other["sha256"] == control["files"][key] and other["lock"] == control["freeze"],
            "Worker identity mismatch")
    trace = direct["trace"]
    require(set(trace) == set(KERNEL[:-2]) and all(
        len(trace[k]) == {"prior":0, "gaussian":1}.get(k,6)
        and all(0<=v<1.e-6 for v in trace[k]) for k in trace), "Solver failed to converge")
    return max(v for row in trace.values() for v in row)


def prepare(root, pin):
    """Authenticate and combine the forecasts. Neither outcomes nor assay masks are in scope."""
    require(pin == P714, "Missing final release")
    paths = folders(root)
    allowed = {paths[712]/"issued.json",*(paths[712]/"inputs"/(s+".npz") for s in SITES)}
    for k in (713,714,715):
        allowed.add(paths[k]/"issued"/"issued.json")
        allowed.update(paths[k]/"issued"/(s+".npz") for s in SITES)
    allowed.update(paths[714]/"workers"/s/"issued.json" for s in SITES)
    allowed.update(paths[715]/"issued"/(s+".json") for s in SITES)
    sys.addaudithook(guard(root.parent,allowed,root))
    code = signatures(root)
    source = views.rna_views(paths[712], P712)
    docs = {k:views._json(paths[k]/"issued"/"issued.json",ISSUES[k]) for k in (713,714,715)}
    transit, kernel, control = docs.values()
    require(all(doc["study"] == k and set(doc["files"]) == {s+".npz" for s in SITES}
                for k,doc in docs.items()) and transit["nominee"] == "transit"
            and kernel["nominee"] == "hierarchical" and tuple(transit["methods"]) == TRANSIT
            and tuple(kernel["names"]) == KERNEL and len(control["names"]) == 22
            and kernel["prior"] == P713 and kernel["folds"] == control["inputs"] == P712
            and control["api"] == API and code["systems_protein_transfer_inputs.py"] == API,
            "Forecast releases differ")
    for doc in (transit,kernel):
        for name,value in doc["code"].items():
            views._verify(Path(name), value)
    views._verify(Path("scripts/systems_protein_transfer_controls.py"), control["code"])
    labels = source["Boston"]["names"].tolist()
    new = {713:TRANSIT,714:KERNEL,715:control["names"]}
    labels.extend(f"{k}.{label}" for k,names in new.items() for label in names)
    expanded, spec, groups = field(labels)
    receipt = {}
    for site,packet in source.items():
        precision = authenticate(paths,site,kernel,control)
        estimates = [packet["predictions"]]
        for k,doc in docs.items():
            filename = site+".npz"
            raw = views._read(paths[k]/"issued"/filename, doc["files"][filename])
            estimates.append(check_forecast(packet,raw,new[k],transit=k==713))
            del raw
        prior = .5*(estimates[0][labels.index("reliability")]+estimates[1][0])
        require(np.array_equal(prior,estimates[2][1]), "Unreproduced 714 prior")
        bundle = {k:packet[k] for k in ("genes","chromosome","minutes","valid")}
        bundle.update(predictions=np.vstack(estimates),names=np.array(labels))
        sha = views._save(root/"frozen"/(site+".npz"),bundle)
        receipt[site] = dict(sha256=sha,solver_max=precision,valid=int(packet["valid"].sum()))
        print(site, receipt[site], flush=True)
    require(signatures(root)==code, "Changed scorer during preparation")
    with (root/"field.json").open("x") as f:
        json.dump(dict(labels=labels,names=expanded,spec=spec,groups=groups,
                       nominees={k:labels.index(name) for k,name in FOCAL.items()},bounds=BOUNDS),
                  f, separators=(",",":"))
    views._write(root/"prepared.json",dict(study=716,plan=PLAN,signatures=code,issues=ISSUES,
                files=receipt,field=digest(root/"field.json"),columns=len(expanded),
                inputs={str(f.relative_to(root.parent)):digest(f) for f in sorted(allowed)}))


def panel_values(source, answer, panel, expected_mask):
    mask = answer["mask"]
    require(all(np.array_equal(source[k],answer[k]) for k in ("genes","chromosome","minutes"))
            and views.sha256(mask).hexdigest()==expected_mask and not (mask & ~source["valid"]).any(),
            "Mask or identity mismatch")
    if panel == "primary":
        return answer["y"][mask]
    k = ("omit1","omit2","omit3").index(panel)
    reduced = np.delete(answer["replicates"][mask],k,axis=1).mean(axis=1)
    values = answer["omissions"][mask,k]
    require(np.allclose(reduced,values,rtol=0.,atol=1.e-12), "Replicate omission mismatch")
    return values


def individuals(panel, table, idx, draws, n):
    return [_row(panel, idx, [int(k)], "fixed", draws, table["intervals"][j], table["undefined"][j])
            for j,k in enumerate(table["indices"][:n-1]) if k<n]



def inputs(root, pin, site, panel):
    """Only for the authorized assessment process. Recover 695 scores separately for audit."""
    paths = folders(root)
    old = paths[695]
    stem = "assessed/"+site+"/"+panel
    allowed = {paths[712]/"issued.json",paths[712]/"score_only"/(site+".npz"),
               old/"SHA256SUMS",old/(stem+".json"),old/(stem+".npz")}
    sys.addaudithook(guard(root.parent, allowed, root))
    receipt = views._json(root/"prepared.json",pin)
    require(receipt["plan"] == PLAN and receipt["issues"] == {str(k):v for k,v in ISSUES.items()}
            and receipt["signatures"] == signatures(root), "Assessment code or inputs changed")
    roster = views._json(root/"field.json",receipt["field"])
    bundle = views._read(root/"frozen"/(site+".npz"),receipt["files"][site]["sha256"])
    require(bundle["names"].tolist()==roster["labels"] and bundle["predictions"].shape==(260,19301),
            "Wrong bank")
    old_files = views._verify(old/"SHA256SUMS",views.MANIFEST).read_text().splitlines()
    files = {name:value for value,name in (s.split(maxsplit=1) for s in old_files)}
    meta = views._json(old/(stem+".json"),files[stem+".json"])
    require(meta["site"]==site and meta["panel"]==panel and meta["prepared"]==views.PREPARED
            and meta["seed"]==655 and meta["joint"]==views.LOCK, "Historical masks changed")
    with np.load(views._verify(old/(stem+".npz"),files[stem+".npz"]),allow_pickle=False) as history:
        expected = {key:history[key] for key in ("chromosomes","counts","mae")}
    answers = views.load_answers(paths[712],site,P712)
    y = panel_values(bundle,answers,panel,meta["mask_sha256"])
    mask = answers["mask"]
    return (roster, y, bundle["predictions"][:,mask], bundle["chromosome"][mask],
            expected, meta["mask_sha256"])


def save_arrays(path, packet):
    with path.open("xb") as f:
        np.savez(f, **packet)
    return digest(path)


def replicate_checks(totals, roster, expected, panel):
    require(all(np.array_equal(expected[k],totals[k]) for k in ("chromosomes","counts")),
            "Changed 695 chromosome coverage")
    old = roster["groups"]["primary"]["old"]
    count = 65417 if panel=="primary" else 209
    gap = float(np.abs(totals["points"][old[:count]]-expected["mae"][:count]).max())
    require(gap<2.e-13,"Unreproduced 695 point scores")
    return dict(compared=count, maximum_error=gap)


def assess(root, pin, site, panel):
    require(site in SITES and (panel=="primary" or
            (site!="EMBL" and panel in ("omit1","omit2","omit3"))),"Wrong program or omission")
    folder = root/"assessed"/site/panel
    path = folder/"report.json"
    if path.exists():
        record = json.loads(path.read_bytes())
        require(record["prepared"]==pin and record["site"]==site and record["panel"]==panel,
                "Stale assessment")
        for name,expected in record["files"].items():
            views._verify(folder/name,expected)
        return
    roster,y,p,chrom,history,mask = inputs(root,pin,site,panel)
    totals = points(y,p,chrom,roster["spec"])
    record = replicate_checks(totals,roster,history,panel)
    m, groups, labels = (roster[k] for k in ("nominees","groups","names"))
    maes = totals["points"]
    gains = {key:float(maes[groups[key]["field"]].min()-maes[idx]) for key,idx in m.items()}
    draws = schedule(panel,gains.values())
    print(site,panel,"n",len(y),"replay",record,"gains",gains,"draws",draws,flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    files = {"loss.npz":save_arrays(folder/"loss.npz",totals|diagnostics(y,p))}
    selected, direct = {}, {}
    fast = accelerator(root/"bounds.dylib")
    for d in draws:
        calculations = uncertainty(totals, m, groups, d, chunk=80 if d==16384 else 32, compute=fast)
        for key,table in calculations.items():
            n = 260 if key=="primary" else 221
            tag = f"{key}_{d}"
            selected[tag] = table.pop("selected")
            direct[tag] = individuals(totals,table,m[key],d,n)
            require(len(direct[tag])==n-1 and len(table["indices"])==n+3*n*(n-1)//2-1,
                    "Incomplete fixed table")
            name = tag+".npz"
            files[name] = save_arrays(folder/name,table)
            row = next(r for r in selected[tag] if r["group"]=="field")
            require(row["gain"] == gains[key], "Selection drift")
            print(tag,labels[row["winner"]],row["gain"],row["lower_97_5"],row["upper_97_5"],
                  min(row["omissions"]),max(row["omissions"]),flush=True)
        del calculations
    require(signatures(root)==views._json(root/"prepared.json",pin)["signatures"], "Source change")
    views._write(folder/"individuals.json",direct)
    files["individuals.json"] = digest(folder/"individuals.json")
    views._write(path,dict(site=site,panel=panel,n=len(y),chromosomes=totals["chromosomes"].tolist(),
                mask=mask,prepared=pin,prior=record,seed=655,draws=draws,files=files,selected=selected))


def conclusion(root, pin):
    receipt = views._json(root/"prepared.json",pin)
    roster = views._json(root/"field.json",receipt["field"])
    require(signatures(root)==receipt["signatures"], "Changed signatures")
    stamps, summary = {}, {}
    for site in SITES:
        reports = {}
        for panel in (["primary"] if site=="EMBL" else ["primary","omit1","omit2","omit3"]):
            folder = root/"assessed"/site/panel
            path = folder/"report.json"
            record = json.loads(path.read_bytes())
            require(record["prepared"]==pin and record["site"]==site and record["panel"]==panel,
                    "Mismatched panels")
            for name,expected in record["files"].items():
                views._verify(folder/name,expected)
            stamps[str(path.relative_to(root))] = digest(path)
            direct = json.loads((folder/"individuals.json").read_bytes())
            reports[panel] = {tag:{**{r["group"]:r for r in rows},
                                   **{roster["names"][r["winner"]]:r for r in direct[tag]}}
                              for tag,rows in record["selected"].items()}
        summary[site] = {}
        for key in FOCAL:
            first = key+"_16384"
            summary[site][key] = {}
            for name,row in reports["primary"][first].items():
                base = [by_name[name] for tag,by_name in reports["primary"].items() if tag.startswith(key+"_")]
                omitted = {label:table[first][name]["gain"] for label,table in reports.items() if label!="primary"}
                summary[site][key][name] = dict(winner=roster["names"][row["winner"]], gain=row["gain"],
                    gain_pct=row["gain_pct"], loss=row["loss"], rival_loss=row["rival_loss"],
                    lower=[r["lower_97_5"] for r in base],upper=[r["upper_97_5"] for r in base],
                    chromosome_min=min(row["omissions"]), chromosome_max=max(row["omissions"]),
                    omitted=omitted, passed=passed(base), strict=passed(base) and all(v>0 for v in omitted.values()))
    tests = {key:{level:{criterion:all(summary[s][key]["field"][criterion] for s in SITES[:count])
                         for criterion in ("passed","strict")} for level,count in (("two",2),("three",3))}
             for key in FOCAL}
    print(tests)
    views._write(root/"assessment.json",dict(study=716,prepared=pin,reports=stamps,tests=tests,summary=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("prepare","assess","summary"))
    parser.add_argument("root",type=Path)
    parser.add_argument("pin")
    parser.add_argument("site",choices=SITES,nargs="?")
    parser.add_argument("panel",choices=("primary","omit1","omit2","omit3"),nargs="?")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.step=="prepare":
        prepare(root,args.pin)
    elif args.step=="assess":
        assess(root,args.pin,args.site,args.panel)
    else:
        conclusion(root,args.pin)


if __name__=="__main__":
    main()

