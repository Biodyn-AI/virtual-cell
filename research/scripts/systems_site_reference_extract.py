"""Study 656. Run exclusively after authorization for the verified study 659 lock."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile

import numpy as np

from scripts.systems_phosphosites import digest, verify
from scripts.systems_phosphosites_overlap import FENG
from scripts.systems_site_reference_rows import DESIGN, HEAD, SHEETS, raw_rows

BINDINGS = "5a16c71e019f5d4727f60ed4d2340a228d05462e63ddc227eed024d11e30c85f"
GROSS_ASSESSMENT = "abc8f1c3bcd8a940b52ebe51e0e1889063dc65b4a399fd8983c069389d1e609b"
GROSS_INPUT = "5fac2f048921e384be2a582da4d140dad00077d89c375ba10e3529fcaafd760b"


def verify_lock(folder,pin):
    if not re.fullmatch("[0-9a-f]{64}",pin):
        raise ValueError("A trusted forecast receipt digest is required")
    verify(folder/"issued.json",pin)
    lock = json.loads((folder/"issued.json").read_bytes())
    if lock["study"]!=659 or set(lock["files"])!={"Feng.npz","Gross.npz"}:
        raise ValueError("Wrong forecasting study or incomplete roster")
    for name,file_pin in lock["files"].items():
        verify(folder/name,file_pin)


def pairs(body,row,labels,na_index=None):
    values = np.full(10,np.nan)
    seen = set()
    pattern = rb'<c r="(['+labels.encode()+rb'])(\d+)"([^>]*?)(?:/>|>(.*?)</c>)'
    for col,number,attrs,content in re.findall(pattern,body,re.S):
        if int(number)!=row or col in seen:
            raise ValueError("Mismatched assay coordinate")
        seen.add(col)
        if b't="e"' in attrs:
            continue
        # A saved formula may have a cached numeric result. Never evaluate it.
        cached = re.search(rb'<v>([^<>]+)</v>',content)
        if cached is None:
            if content and content!=b"<v/>":
                raise ValueError("Nonempty assay cell without numeric cache")
            continue
        if b't="s"' in attrs and na_index is not None and int(cached[1])==na_index:
            continue
        if b't="' in attrs and b't="n"' not in attrs:
            raise ValueError("Unexpected nonnumeric assay cell")
        values[labels.index(col.decode())] = float(cached[1])
    if np.isinf(values).any():
        raise ValueError("Infinite assay entry")
    panel_values = values.reshape(5,2)
    return (panel_values[1:]-panel_values[0]).T


def contrasts(book,sheet,roster):
    allowed = {r[0] for r in roster}
    if len(allowed)!=len(roster):
        raise ValueError("Row appears twice")
    # This pinned workbook encodes absent values as literal shared string NA.
    prefix = book.read("xl/sharedStrings.xml").split(b"</si>",103)
    if not prefix[102].endswith(b"<si><t>NA</t>"):
        raise ValueError("Unexpected missing-value dictionary")
    with book.open(f"xl/worksheets/sheet{sheet}.xml") as items:
        found = {row:pairs(body,row,SHEETS[sheet][2],na_index=102)
                 for row,body in raw_rows(items) if row in allowed}
    if set(found)!=allowed:
        raise ValueError("Missing physical row")
    return found


def typical(samples):
    stack = np.stack(samples)
    out = np.full(stack.shape[1:],np.nan)
    for index in np.ndindex(out.shape):
        values = stack[(slice(None),*index)]
        available = values[np.isfinite(values)]
        if len(available):
            out[index] = median(available)
    return out


def aggregate(backbones):
    return typical([typical(entries) for entries in backbones.values()])


def total_rows(rows,roster):
    preferred = {acc for _,acc,_,clean in roster if clean}
    proteins = defaultdict(lambda:defaultdict(list))
    for number,acc,backbone,clean in roster:
        if clean or acc not in preferred:
            proteins[acc][backbone].append(rows[number])
    policy = {acc:("site_free" if acc in preferred else "all") for acc in proteins}
    return {acc:aggregate(backbones) for acc,backbones in proteins.items()},policy


def panel(design,direct,totals):
    n,t = len(design["channel"]),len(design["minutes"])
    if direct.shape!=totals.shape or direct.shape[1:]!=(n,t) or direct.ndim!=3:
        raise ValueError("Unexpected panel shape")
    # Arithmetic mean requires both paired early replicates. Gross supplies
    # one summary. Missing values propagate and remain explicit in the packet.
    y = direct.mean(0)
    return dict(**design,log2fc=y,by_run=direct,finite=np.isfinite(y),
                complete=np.isfinite(y).all(1),total_by_run=totals,
                corrected=(direct-totals).mean(0))


def gross(design,measured):
    y = np.array([measured[name] for name in design["channel"]],float)
    total = np.array([measured[name] if name else np.full(y.shape[1],np.nan) for name in design["total"]])
    if not np.isfinite(y).all() or not np.isfinite(total[np.asarray(design["total"])!=""]).all():
        raise ValueError("Historical Gross channels incomplete")
    return panel(design,y[None,:,:],total[None,:,:])


def early(design,threshold,contrasts,roster,totals,policy):
    sites = defaultdict(lambda:defaultdict(list))
    for row,site,quality,peptide in roster:
        if quality>=threshold:
            sites[site][peptide].append(contrasts[row])
    if set(sites)!=set(design["site1"]):
        raise ValueError("Wrong site aggregation scope")
    raw = np.stack([aggregate(sites[s]) for s in design["site1"]],axis=1)
    acc = [channel.split("_")[0] for channel in design["channel"]]
    total = np.stack([totals.get(a,np.full((2,4),np.nan)) for a in acc],axis=1)
    measurements = panel(design,raw,total)
    measurements["total_policy"] = np.array([policy.get(a,"unavailable") for a in acc])
    return measurements


def extract(forecasts,pin,issued,bindings,source,previous,dest):
    verify_lock(forecasts,pin)
    verify(issued/"issued.json",DESIGN)
    receipt = json.loads((issued/"issued.json").read_bytes())
    for name,value in receipt["files"].items():
        verify(issued/name,value)
    verify(bindings,BINDINGS)
    match = json.loads(bindings.read_bytes())
    if match["design"]!=DESIGN or match["header"]!=list(HEAD):
        raise ValueError("Unregistered early design")
    panels = {}
    for key in ("Feng60","Feng19","Gross"):
        with np.load(issued/(key+".npz")) as f:
            panels[key] = dict(f)
    if dest.exists():
        raise FileExistsError(dest)
    # First assay access. The caller must supply the independently obtained lock.
    verify(source,FENG["feng-time.xlsx"])
    verify(previous,GROSS_ASSESSMENT)
    historical = json.loads(previous.read_bytes())
    if historical["source"]!=GROSS_INPUT or historical["minutes"]!=panels["Gross"]["minutes"].tolist():
        raise ValueError("Gross provenance or timing mismatch")
    output = {"Gross":gross(panels["Gross"],historical["measured_log2"])}
    with ZipFile(source) as book:
        phospho = contrasts(book,3,match["phospho"])
        global_changes = contrasts(book,2,match["global_rows"])
    totals,policy = total_rows(global_changes,match["global_rows"])
    for q in (60,19):
        name = f"Feng{q}"
        output[name] = early(panels[name],q,phospho,match["phospho"],totals,policy)
    verify_lock(forecasts,pin)
    dest.mkdir()
    counts = {}
    for key,packet in output.items():
        np.savez_compressed(dest/(key+".npz"),**packet)
        primary = packet["stratum"]=="core" if key=="Gross" else ~packet["prior_gene"]
        counts[key] = dict(rows=len(primary),complete=int(packet["complete"].sum()),
                           main_complete=int((packet["complete"]&primary).sum()),
                           finite=int(packet["finite"].sum()),by_clock=packet["finite"].sum(0).tolist(),
                           total_complete=int(np.isfinite(packet["corrected"]).all(1).sum()))
    report = dict(study=656,forecast=pin,design=DESIGN,bindings=BINDINGS,code=digest(Path(__file__)),
                  early_workbook=FENG["feng-time.xlsx"],late_assessment=GROSS_ASSESSMENT,coverage=counts,
                  files={f.name:digest(f) for f in sorted(dest.iterdir())})
    result = dest/"reference.json"
    result.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(digest(result),counts)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forecasts","issued","bindings","source","previous","dest"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--pin",required=True)
    extract(**vars(parser.parse_args()))
