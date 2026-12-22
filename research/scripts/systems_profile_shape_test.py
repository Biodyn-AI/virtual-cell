"""Study 785. Score the frozen nonlinear expression model on historical EGF assays."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_profile_shape as issue
from scripts import systems_response_basis_test as basis
from scripts import systems_contact_response_test as distal
from scripts import systems_cis_dynamics_test as local
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders

PLAN = "f291d929a0f806efdd20495a6a641c4010ed8a21851f028eccc103aa9bb51cad"
PRIOR = "83628c781b93163c28026d9c9a238d776b950d6d36c5ab4458d79618bc6b6389"
HISTORY = "471cbeb403ee257ef09338b82b4dd68fe2808f16731c3478e1860cd382f319ce"
CLOCK_PINS = {
    "GSE152409":"f1f0a2a57fa01467bfe4895a0b34060481950fe0b1fc11076502302fce56c6c3",
    "GSE282654":"c855db840be65a45a478589b8f26e3f8d93015f28de77cae9f751161f946cc36",
    "OHSU":"0ac06d2d9f96829c72d1603972b6f9c5b9c4272519725072aeb1675af2f09306"}
NOMINEE, NET = "784.shape","784.shape_net"
NEW = ["784."+m for m in issue.model.NAMES]
ADDED = ["784.shape_kernel","784.shape_linear"]
MATCHED = ["776.basis_conventional","776.profile_flat","776.profile_ridge","776.profile_boost"]
PROGRAMS = {**{s:[s] for s in local.SERIES},**local.PAIRED}


def field(labels):
    if len(labels)!=185 or labels[176:]!=NEW:
        raise ValueError("Different shape roster")
    old_labels = basis.field(labels[:176])[0]
    names,spec = build_field(labels)
    groups = contenders(labels,spec,176,basis.CONTROLS+ADDED,[NOMINEE])[NOMINEE]
    a,b = np.array([s[:2] for s in spec]).T
    eligible = groups["field"]
    for tag,first in (("current",102),("profiles",155),("shapes",176)):
        groups[tag] = eligible[a[eligible]>=first]
    groups["through750"] = np.flatnonzero(b<155)
    groups["unrestricted"] = np.flatnonzero(np.arange(len(names))!=labels.index(NOMINEE))
    for tag,members in (("prior_controls",basis.CONTROLS),("prior_matched",MATCHED),
                        ("matched",MATCHED+ADDED)):
        valid = np.isin(labels,members)
        groups[tag] = np.flatnonzero(valid[a]&valid[b])
    if [names[j] for j in groups["historical"]]!=old_labels:
        raise ValueError("Earlier labels or pair ordering changed")
    return names,spec,groups


def repeat(rows):
    triggers = {"unrestricted","field","current","profiles","shapes"}
    return any(r["model"]==NOMINEE and r["comparison"] in triggers and r["gain"]>0 for r in rows)


def passes(panel):
    grouped = {}
    for rows in panel["runs"].values():
        for r in rows:
            grouped.setdefault(r["model"]+"/"+r["comparison"],[]).append(r)
    return {k:all(min(r["gain"],r["lower_97_5"],*r["omissions"])>0 for r in runs)
            for k,runs in grouped.items() if len(runs)==len(panel["runs"])}


def contrasts(v,n,labels,individuals,groups,draws):
    count = len(individuals)
    main = compare(v,n,labels,count,{NOMINEE:groups},draws,637)[NOMINEE]
    net = compare(v[:,:,:count],n,individuals,count,{NET:{}},draws,637)[NET]
    return main+net


def match_previous(earlier,values,indices,late):
    # The 783 single-clock readback summed contiguous blocks rather than reduceat.
    saved = values[:,:,indices]
    if late:
        np.testing.assert_allclose(saved,earlier,atol=1.e-9,rtol=0.)
    else:
        np.testing.assert_array_equal(saved,earlier)
    return float(np.max(np.abs(saved-earlier)))


def columns(series,minutes,names,late):
    selected = []
    for s in names:
        use = series==s
        if late:
            use &= minutes==1440
        ids = np.flatnonzero(use)
        if not len(ids) or (late and len(ids)!=1):
            raise ValueError("Missing or repeated clock")
        selected.append(ids)
    return selected


def parents(key,links,seen):
    expected = list("0123") if key=="join" else ([] if len(key)==2 else issue.parents(int(key)))
    if sorted(links)!=expected or any(seen.setdefault(k,v)!=v for k,v in links.items()):
        raise ValueError("Inconsistent forecast dependency")


def read_predictions(root,pin):
    directory = root/"2026-12-18-systems-profile-shape"
    seen = {"join":pin}
    for key in ["join",*"0123",*issue.PAIRS]:
        folder = directory/("issued" if key=="join" else "fold"+key)
        path = inventory(folder,seen[key],["predictions.npz"])["predictions.npz"]
        note = json.loads((folder/"issued.json").read_bytes())
        names = issue.model.BASE if key in issue.PAIRS else issue.model.NAMES
        if (note["study"]!=784 or note["key"]!=key or note["source"]!=issue.SOURCE
                or note["plan"]!=issue.PLAN or note["code"]!=issue.stamp() or note["names"]!=list(names)):
            raise ValueError("Unexpected release")
        parents(key,note["inputs"],seen)
        if key=="join":
            if note["nominee"]!="shape":
                raise ValueError("Unexpected nomination")
            with np.load(path) as z:
                metadata = {k:z[k] for k in (*issue.AXES,"fold")}
                np.testing.assert_array_equal(z["names"],names)
                pred = z["log2_change"]
            if pred.shape!=(9,19301,17) or not np.isfinite(pred).all():
                raise ValueError("Malformed join")
            continue
        if note["prior_fold"]!=issue.PRIOR[key] or note["cis_fold"]!=issue.old.PRIOR[key]:
            raise ValueError("Unexpected base estimates")
        indices = np.flatnonzero(np.isin(metadata["fold"],list(map(int,key))))
        with np.load(path) as z:
            for k in issue.AXES:
                np.testing.assert_array_equal(z[k],metadata[k])
            np.testing.assert_array_equal(z["ids"],indices)
            np.testing.assert_array_equal(z["names"],names)
            values = z["log2_change"]
        if values.shape!=(len(names),len(indices),17) or not np.isfinite(values).all():
            raise ValueError("Malformed fold")
        if key in issue.OUTER:
            np.testing.assert_array_equal(values,pred[:,indices])
    return metadata,pred


def recover(root,pin):
    """Match earlier forecasts and all 17 columns before opening the assessment."""
    meta,forecasts = read_predictions(root,pin)
    def scores(name,checksum):
        path = root/("2026-12-18-systems-"+name+"-test")/"scores/comparisons.json.gz"
        return local.transit.verified(path,checksum)
    previous = scores("response-basis",PRIOR)
    history = local.transit.verified(root/"2026-12-18-systems-hacat-history/systems_hacat_history.json.gz",HISTORY)
    if (previous["plan"]!=basis.PLAN or previous["methods"]!=46376 or previous["names"]!=history["methods"]
            or history["prior"]["issued"]!=previous["issued"] or history["prior"]["score"]!=PRIOR):
        raise ValueError("Historical field changed")
    contacts = scores("contact-response",previous["previous"])
    direct = scores("cis-dynamics",contacts["previous"])
    bank = np.empty((185,19301,17))
    bank[176:] = forecasts
    for prior,loader,slot in ((previous,basis,slice(155,176)),(contacts,distal,slice(133,155)),
                              (direct,local,slice(102,133))):
        resources()
        axes,values = loader.read_predictions(root,prior["issued"])
        for k,v in meta.items():
            np.testing.assert_array_equal(axes[k],v)
        bank[slot] = values
        del values
    path = root/"2026-12-18-systems-cis-dynamics-test/scores/direct.npz"
    if digest(path)!=direct["direct"]:
        raise ValueError("Direct estimates changed")
    with np.load(path) as z:
        for k,v in meta.items():
            np.testing.assert_array_equal(z[k],v)
        np.testing.assert_array_equal(z["names"],previous["names"][:102])
        bank[:102] = z["log2_change"]
    path = inventory(root/"2026-12-18-systems-egf-folds/issued",issue.SOURCE["egf-folds"],["assessment.npz"])
    with np.load(path["assessment.npz"]) as z:
        for k,v in meta.items():
            np.testing.assert_array_equal(z[k],v)
        truth = z["log2_change"]
    if truth.shape!=(19301,17) or np.isfinite(truth).sum()!=271536 or (truth==0).sum()!=550:
        raise ValueError("Observation coverage changed")
    return meta,truth,bank,previous


def assess(dest,pin):
    if digest(dest/"plan.md")!=PLAN or digest(REPO/"docs/repeat_systems_profile_shape_test_plan.md")!=PLAN:
        raise ValueError("Assessment plan changed")
    resources()
    meta,y,bank,previous = recover(dest.parent,pin)
    individuals = previous["names"]+NEW
    labels,spec,g = field(individuals)
    out = dest/"scores"
    out.mkdir()
    report = dict(study=785,plan=PLAN,issued=pin,sources=issue.SOURCE,seed=637,previous=PRIOR,
                  history=HISTORY,names=individuals,methods=len(labels),panels={},
                  groups={k:len(v) for k,v in g.items()})
    table,detail = [],[]
    schedule = [(s,False) for s in PROGRAMS]+[(s,True) for s in CLOCK_PINS]
    for name,late in schedule:
        resources()
        series = PROGRAMS[name]
        endpoint = name+("_1440" if late else "_coding")
        cols = columns(meta["series"],meta["minutes"],series,late)
        if len(cols)==1 and not late:
            detail.extend(distal.describe(y,bank,np.ones(len(y),bool),cols[0],meta["minutes"],endpoint,individuals))
        values,counts,roster = local.sums(y,bank,meta["chromosome"],np.ones(len(y),bool),cols,spec)
        if late:
            path = dest.parent/"2026-12-18-systems-hacat-history"/(endpoint+".npz")
            expected = CLOCK_PINS[name]
        else:
            path = dest.parent/"2026-12-18-systems-response-basis-test/scores"/(endpoint+".npz")
            expected = previous["panels"][endpoint]["totals"]
        if digest(path)!=expected:
            raise ValueError("Changed prior total packet")
        with np.load(path) as z:
            for k,v in (("series",series),("chromosome",roster),("counts",counts)):
                np.testing.assert_array_equal(z[k],v)
            gap = match_previous(z["values"],values,g["historical"],late)
        output = out/(endpoint+".npz")
        with output.open("xb") as f:
            np.savez_compressed(f,chromosome=roster,series=series,counts=counts,values=values)
        panel = dict(series=list(series),chromosomes=roster,totals=digest(output),previous_totals=expected,
                     maximum_difference=gap,observations=counts.sum(1).tolist(),runs={})
        for draws in (16384,65536):
            resources()
            rows = contrasts(values,counts,labels,individuals,g,draws)
            panel["runs"][str(draws)] = rows
            for record in rows:
                row = dict(endpoint=endpoint,**record)
                omitted = row.pop("omissions")
                row.update(omission_min=min(omitted),omission_positive=sum(v>0 for v in omitted))
                table.append(row)
                if record["model"]==NOMINEE and record["comparison"] in (
                        "field","unrestricted","single","historical","controls","776.stack_no_regions"):
                    print(endpoint,draws,record["comparison"],record["winner"],record["gain_pct"],
                          record["lower_pct_97_5"],record["upper_pct_97_5"],flush=True)
            if not repeat(rows):
                break
        panel["decisions"] = passes(panel)
        report["panels"][endpoint] = panel
    if report["panels"]["GSE282654_coding"]["runs"]!=report["panels"]["GSE282654_1440"]["runs"]:
        raise ValueError("Identical time panels diverged")
    report["decisions"] = local.decisions(report["panels"])
    late = [report["panels"][s+"_1440"]["decisions"] for s in CLOCK_PINS]
    report["late_decisions"] = {k:all(x[k] for x in late) for k in sorted(set.intersection(*map(set,late)))}
    report["metrics"] = local.csv_table(out/"metrics.csv",detail)
    report["summary"] = local.csv_table(out/"summary.csv",table)
    path = out/"comparisons.json.gz"
    with path.open("xb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",mtime=0) as f:
        f.write(json.dumps(report,separators=(",",":"),allow_nan=False).encode())
    print("Complete",digest(path),flush=True)


if __name__=="__main__":
    assess(Path(sys.argv[1]).resolve(),sys.argv[2])
